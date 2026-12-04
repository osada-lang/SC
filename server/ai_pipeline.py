import os
import sys
import time
import cv2
import numpy as np
import scipy.spatial.transform
import onnxruntime as ort
import insightface
from insightface.app import FaceAnalysis

# MediaPipe 手の骨格検出
try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False

# =====================================================================
# ArcFace 基準ランドマーク (Inswapper 128px, Ghost 256px, LivePortrait 512px)
# =====================================================================
ARCFACE_DST_128 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041]
], dtype=np.float32)

ARCFACE_DST_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041]
], dtype=np.float32)

ARCFACE_DST_256 = ARCFACE_DST_112 * (256.0 / 112.0)
ARCFACE_DST_512 = ARCFACE_DST_112 * (512.0 / 112.0)


# =====================================================================
# 1. SLERP (球面線形補間: 潜在空間での歪みのない顔モーフィング)
# =====================================================================
def extract_euler_rotation(pitch, yaw, roll) -> np.ndarray:
    """LivePortrait 3D頭部姿勢 (Pitch/Yaw/Roll) の安全な回転行列抽出"""
    p_val = float(np.asarray(pitch).flat[0])
    y_val = float(np.asarray(yaw).flat[0])
    r_val = float(np.asarray(roll).flat[0])
    rot = scipy.spatial.transform.Rotation.from_euler('xyz', [p_val, y_val, r_val], degrees=True).as_matrix()
    return rot.astype(np.float32)

def slerp_vectors(v0: np.ndarray, v1: np.ndarray, t: float, dot_threshold=0.9995) -> np.ndarray:
    v0_norm = v0 / np.linalg.norm(v0)
    v1_norm = v1 / np.linalg.norm(v1)
    
    dot = np.dot(v0_norm, v1_norm)
    if dot > dot_threshold:
        res = v0_norm + t * (v1_norm - v0_norm)
        return res / np.linalg.norm(res)
    
    dot = np.clip(dot, -1.0, 1.0)
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    
    theta_t = theta_0 * t
    sin_theta_t = np.sin(theta_t)
    
    s0 = np.sin(theta_0 - theta_t) / sin_theta_0
    s1 = sin_theta_t / sin_theta_0
    
    res = (s0 * v0_norm) + (s1 * v1_norm)
    return res / np.linalg.norm(res)


# =====================================================================
# 2. 完全同化 自然肌色 LAB カラーマッチング (赤黒さ・白浮きの完全消滅)
# =====================================================================
def apply_reinhard_color_transfer(swapped_crop: np.ndarray, original_crop: np.ndarray) -> np.ndarray:
    """
    ターゲット顔の色・明るさ・血色感を、配信者自身の首・頬・部屋の照明に自然に同化 (赤黒さの過剰ゲインを排除)
    """
    try:
        src_lab = cv2.cvtColor(swapped_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(original_crop, cv2.COLOR_BGR2LAB).astype(np.float32)

        src_mean = src_lab.mean(axis=(0, 1))
        ref_mean = ref_lab.mean(axis=(0, 1))

        # 赤黒い変色を防ぐソフト同調 (色相の極端なオーバーフローを完全抑制)
        matched_lab = src_lab.copy()
        matched_lab[:, :, 0] = np.clip(src_lab[:, :, 0] - src_mean[0] + ref_mean[0], 0, 255)
        matched_lab[:, :, 1] = np.clip(src_lab[:, :, 1] * 0.40 + (src_lab[:, :, 1] - src_mean[1] + ref_mean[1]) * 0.60, 0, 255)
        matched_lab[:, :, 2] = np.clip(src_lab[:, :, 2] * 0.40 + (src_lab[:, :, 2] - src_mean[2] + ref_mean[2]) * 0.60, 0, 255)

        return cv2.cvtColor(matched_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    except Exception:
        return swapped_crop


# =====================================================================
# 3. AI入力前・髭テクスチャ完全消滅フィルター (Pre-Inswapper Stubble Cleanser)
# =====================================================================
def cleanse_pre_inswapper_stubble(crop_128: np.ndarray) -> np.ndarray:
    """
    AIに渡す直前のクロップ画像から、アゴ・鼻下・口周りの髭のざらつきや暗い影を完全に平滑化
    これにより、Inswapperが髭を1ピクセルも生成しないツルツルの女性肌として認識する
    """
    try:
        h, w = crop_128.shape[:2]
        cleansed = crop_128.copy()

        # 鼻の下〜アゴ周り領域 (h: 50%〜100%)
        jaw_y1 = int(h * 0.50)
        jaw_roi = cleansed[jaw_y1:h, :]

        # 頬の健康的な肌色をサンプリング
        cheek_roi = cleansed[int(h * 0.32):int(h * 0.48), int(w * 0.22):int(w * 0.78)]
        base_color = cheek_roi.mean(axis=(0, 1))

        # 髭や暗い影のテクスチャを強力に平滑化
        bilateral_jaw = cv2.bilateralFilter(jaw_roi, d=11, sigmaColor=90, sigmaSpace=90)
        
        # 暗い髭ピクセルを肌色へブライトニング
        gray_jaw = cv2.cvtColor(jaw_roi, cv2.COLOR_BGR2GRAY)
        dark_mask = np.clip((base_color.mean() * 0.95 - gray_jaw) / (base_color.mean() * 0.35 + 1e-5), 0.0, 1.0)
        dark_mask = cv2.GaussianBlur(dark_mask, (13, 13), 0)[:, :, np.newaxis]

        # 影を持ち上げてツルツル肌へ置き換え
        flattened_jaw = cv2.addWeighted(bilateral_jaw, 0.60, np.full_like(jaw_roi, base_color, dtype=np.uint8), 0.40, 0)
        cleansed[jaw_y1:h, :] = (jaw_roi.astype(np.float32) * (1.0 - dark_mask * 0.90) +
                                 flattened_jaw.astype(np.float32) * (dark_mask * 0.90)).astype(np.uint8)

        return cleansed
    except Exception:
        return crop_128
class AIFaceSwapPipeline:
    def __init__(self, models_dir="models", default_target_path=None):
        self.models_dir = models_dir
        self.providers = self._get_optimal_providers()
        print(f"[AI Pipeline Pro] 使用プロバイダー: {self.providers}")

        # パラメータ設定 (デフォルト最小値設定: スライダー操作で効果を劇的実感)
        self.mix_ratio = 0.80          # 顔ミックス比率 (ターゲット造形美を80%キープ)
        self.enable_gfpgan = False     # GFPGAN超解像 (デフォルトOFF)
        self.gfpgan_weight = 0.50      # GFPGAN復元強度
        self.enable_face_parser = True # 手の透け防止オクルージョンマスク (MediaPipe)
        self.exclude_mouth = False     # 口元・唇・歯の完全保護 (デフォルトOFF)
        self.sharpness = 1.0           # シャープネス (デフォルト最小 1.0x)
        self.skin_blend = 0.50         # 元の顔馴染ませ率 (デフォルト50%最大値)
        self.beauty_smooth = 0.00      # 美肌スムージング (デフォルト最小 0%)
        self.beauty_whitening = 0.00   # トーンアップ美白 (デフォルト最小 0%)
        self.concealer_strength = 0.00 # 口元影・髭ノイズ消去コンシーラー (デフォルト最小 0%)
        self.lip_tint = 0.00           # 血色リップグロス・ティント (デフォルト最小 0%)
        self.blush_tint = 0.00         # ふんわり血色チーク (デフォルト最小 0%)

        # 動的アダプティブEMA追従フィルター
        self.prev_kps = None

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # 1. 顔検出モデル (FaceAnalysis - 爆速リアルタイム30FPS最適化)
        print("[AI Pipeline Pro] FaceAnalysis を初期化中 (リアルタイム30FPS最適化モード)...")
        self.app = FaceAnalysis(name="buffalo_l", allowed_modules=['detection', 'landmark_2d_106', 'recognition'])
        self.app.prepare(ctx_id=0, det_size=(320, 320))

        # 2. LivePortrait 3D表情駆動本格エンジン (512px単一エンジン)
        lp_feat_path = os.path.join(models_dir, "live_portrait_feature_extractor.onnx")
        lp_mot_path = os.path.join(models_dir, "live_portrait_motion_extractor.onnx")
        lp_gen_path = os.path.join(models_dir, "live_portrait_generator.onnx")
        self.use_live_portrait = False
        self.lp_feat_session = None
        self.lp_mot_session = None
        self.lp_gen_session = None

        if os.path.exists(lp_feat_path) and os.path.exists(lp_mot_path) and os.path.exists(lp_gen_path):
            try:
                print("[AI Pipeline Pro] LivePortrait 3D (512px単一エンジン) を初期化中...")
                self.lp_feat_session = ort.InferenceSession(lp_feat_path, providers=self.providers, sess_options=sess_opts)
                self.lp_mot_session = ort.InferenceSession(lp_mot_path, providers=self.providers, sess_options=sess_opts)
                self.lp_gen_session = ort.InferenceSession(lp_gen_path, providers=self.providers, sess_options=sess_opts)
                self.use_live_portrait = True
                print("🚀 [AI Pipeline Pro] 512px LivePortrait 3D 単一エンジン稼働準備完了！")
            except Exception as e:
                print(f"[AI Pipeline Pro] LivePortrait 512px 初期化警告: {e}")
        else:
            print("[AI Pipeline Pro] ⚠️ 512pxモデル未検出。顔交換はバイパスされます (128/256px完全撤廃)")

        # 4. GFPGAN v1.4 超解像モデル (512px)
        gfpgan_path = os.path.join(models_dir, "GFPGANv1.4.onnx")
        self.gfpgan_session = None
        if os.path.exists(gfpgan_path):
            try:
                print(f"[AI Pipeline Pro] GFPGAN v1.4 超解像モデルをロード中...")
                self.gfpgan_session = ort.InferenceSession(gfpgan_path, providers=self.providers, sess_options=sess_opts)
                self.gfpgan_input_name = self.gfpgan_session.get_inputs()[0].name
                print("[AI Pipeline Pro] GFPGAN v1.4 超解像エンジン準備完了 (512px)")
            except Exception as e:
                print(f"[AI Pipeline Pro] GFPGAN 初期化警告: {e}")

        # 4. MediaPipe Hands 手の骨格検出エンジン
        self.mp_hands = None
        if HAS_MEDIAPIPE:
            try:
                print("[AI Pipeline Pro] MediaPipe Hands (手の骨格AI) を初期化中...")
                self.mp_hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                print("[AI Pipeline Pro] MediaPipe Hands 準備完了 (オクルージョン保護)")
            except Exception as e:
                print(f"[AI Pipeline Pro] MediaPipe Hands 初期化警告: {e}")

        # ターゲット顔キャッシュ
        self.targets = {}
        self.current_target_id = None
        self.current_target_face = None

        if default_target_path and os.path.exists(default_target_path):
            self.set_target_from_file("default", default_target_path)

        self.last_frame_time = time.time()
        print("[AI Pipeline Pro] パイプライン準備完了 (自然肌色＆完全同化版)")

    def _get_optimal_providers(self):
        available = ort.get_available_providers()
        providers = []
        if 'CUDAExecutionProvider' in available:
            providers.append('CUDAExecutionProvider')
        if 'CoreMLExecutionProvider' in available:
            providers.append('CoreMLExecutionProvider')
        providers.append('CPUExecutionProvider')
        return providers

    def set_target_from_file(self, target_id: str, image_path: str) -> bool:
        img = cv2.imread(image_path)
        if img is None:
            return False

        faces = self.app.get(img)
        if len(faces) == 0:
            return False

        target_face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
        
        target_dict = {
            "image_path": image_path,
            "face": target_face,
            "embedding": target_face.normed_embedding.copy(),
            "lp_feature_volume": None,
            "lp_target_motion_points": None
        }

        # LivePortrait 3Dモデル用キャッシュ事前計算 (入力仕様: 256x256)
        if self.use_live_portrait and self.lp_feat_session is not None:
            try:
                M256, _ = cv2.estimateAffinePartial2D(target_face.kps, ARCFACE_DST_256)
                if M256 is not None:
                    crop_256 = cv2.warpAffine(img, M256, (256, 256), borderMode=cv2.BORDER_REPLICATE)
                    crop_rgb = cv2.cvtColor(crop_256, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    crop_blob = np.transpose(crop_rgb, (2, 0, 1))[np.newaxis, ...]

                    # 1. Feature Volume 抽出 (256x256)
                    feat_input_name = self.lp_feat_session.get_inputs()[0].name
                    feat_volume = self.lp_feat_session.run(None, {feat_input_name: crop_blob})[0]
                    target_dict["lp_feature_volume"] = feat_volume

                    # 2. ターゲットの基準モーション抽出 (256x256)
                    mot_input_name = self.lp_mot_session.get_inputs()[0].name
                    mot_out = self.lp_mot_session.run(None, {mot_input_name: crop_blob})
                    pitch, yaw, roll, scale, translation, expression, motion_points = mot_out[:7]

                    rot = extract_euler_rotation(pitch, yaw, roll)
                    target_motion_points = scale * (motion_points @ rot.T + expression) + translation
                    target_dict["lp_target_motion_points"] = target_motion_points
                    print(f"✓ [LivePortrait] ターゲット「{target_id}」の3D立体特徴量キャッシュ完了！")
            except Exception as e:
                print(f"[LivePortrait] ターゲット特徴量抽出警告: {e}")

        self.targets[target_id] = target_dict
        self.current_target_id = target_id
        self.current_target_face = target_face
        return True

    def select_target(self, target_id: str) -> bool:
        if target_id not in self.targets:
            return False
        
        target_dict = self.targets[target_id]
        if self.use_live_portrait and self.lp_feat_session is not None and target_dict.get("lp_feature_volume") is None:
            try:
                img = cv2.imread(target_dict["image_path"])
                target_face = target_dict["face"]
                M256, _ = cv2.estimateAffinePartial2D(target_face.kps, ARCFACE_DST_256)
                if img is not None and M256 is not None:
                    crop_256 = cv2.warpAffine(img, M256, (256, 256), borderMode=cv2.BORDER_REPLICATE)
                    crop_rgb = cv2.cvtColor(crop_256, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    crop_blob = np.transpose(crop_rgb, (2, 0, 1))[np.newaxis, ...]

                    feat_input_name = self.lp_feat_session.get_inputs()[0].name
                    feat_volume = self.lp_feat_session.run(None, {feat_input_name: crop_blob})[0]
                    target_dict["lp_feature_volume"] = feat_volume

                    mot_input_name = self.lp_mot_session.get_inputs()[0].name
                    mot_out = self.lp_mot_session.run(None, {mot_input_name: crop_blob})
                    pitch, yaw, roll, scale, translation, expression, motion_points = mot_out[:7]

                    rot = extract_euler_rotation(pitch, yaw, roll)
                    target_dict["lp_target_motion_points"] = scale * (motion_points @ rot.T + expression) + translation
                    print(f"✓ [LivePortrait] ターゲット「{target_id}」の3D特徴量を即座に生成完了！")
            except Exception as e:
                print(f"[LivePortrait] ターゲット即時生成警告: {e}")

        self.current_target_id = target_id
        self.current_target_face = target_dict["face"]
        print(f"[AI Pipeline Pro] アクティブターゲットを切り替え完了: {target_id}")
        return True

    def set_parameters(self, mix_ratio=None, enable_gfpgan=None, gfpgan_weight=None, enable_face_parser=None, exclude_mouth=None, sharpness=None, skin_blend=None, beauty_smooth=None, beauty_whitening=None, concealer_strength=None, lip_tint=None, blush_tint=None, **kwargs):
        if mix_ratio is not None:
            self.mix_ratio = float(np.clip(mix_ratio, 0.0, 1.0))
        if enable_gfpgan is not None:
            self.enable_gfpgan = bool(enable_gfpgan)
        if gfpgan_weight is not None:
            self.gfpgan_weight = float(np.clip(gfpgan_weight, 0.0, 1.0))
        if enable_face_parser is not None:
            self.enable_face_parser = bool(enable_face_parser)
        if exclude_mouth is not None:
            self.exclude_mouth = bool(exclude_mouth)
        if sharpness is not None:
            self.sharpness = float(np.clip(sharpness, 0.0, 3.0))
        if skin_blend is not None:
            self.skin_blend = float(np.clip(skin_blend, 0.0, 1.0))
        if beauty_smooth is not None:
            self.beauty_smooth = float(np.clip(beauty_smooth, 0.0, 1.0))
        if beauty_whitening is not None:
            self.beauty_whitening = float(np.clip(beauty_whitening, 0.0, 1.0))
        if concealer_strength is not None:
            self.concealer_strength = float(np.clip(concealer_strength, 0.0, 1.0))
        if lip_tint is not None:
            self.lip_tint = float(np.clip(lip_tint, 0.0, 1.0))
        if blush_tint is not None:
            self.blush_tint = float(np.clip(blush_tint, 0.0, 1.0))

    def get_status(self):
        return {
            "current_target_id": self.current_target_id,
            "available_targets": list(self.targets.keys()),
            "mix_ratio": self.mix_ratio,
            "enable_gfpgan": self.enable_gfpgan and (self.gfpgan_session is not None),
            "gfpgan_ready": (self.gfpgan_session is not None),
            "gfpgan_weight": self.gfpgan_weight,
            "enable_face_parser": self.enable_face_parser,
            "exclude_mouth": self.exclude_mouth,
            "sharpness": self.sharpness,
            "skin_blend": self.skin_blend,
            "beauty_smooth": self.beauty_smooth,
            "beauty_whitening": self.beauty_whitening,
            "concealer_strength": self.concealer_strength,
            "lip_tint": self.lip_tint,
            "blush_tint": self.blush_tint,
            "active_engine": (
                "LivePortrait 3D (512pxネイティブ立体エンジン)" if self.use_live_portrait else "512px未準備 (顔交換オフ・素通し)"
            ),
            "providers": self.providers
        }

    def _enhance_face_gfpgan(self, cropped_face_512: np.ndarray) -> np.ndarray:
        if self.gfpgan_session is None:
            return cropped_face_512
        try:
            rgb = cv2.cvtColor(cropped_face_512, cv2.COLOR_BGR2RGB).astype(np.float32)
            norm = (rgb / 127.5) - 1.0
            norm = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]

            out = self.gfpgan_session.run(None, {self.gfpgan_input_name: norm})[0]
            out_img = np.squeeze(out, axis=0).transpose(1, 2, 0)
            out_img = np.clip((out_img + 1.0) * 127.5, 0, 255).astype(np.uint8)
            enhanced_512 = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)

            w = self.gfpgan_weight
            blended_512 = cv2.addWeighted(cropped_face_512, 1.0 - w, enhanced_512, w, 0)
            return blended_512
        except Exception:
            return cropped_face_512

    def _apply_eye_micro_sharpness(self, face_bgr_512: np.ndarray) -> np.ndarray:
        """瞳・まつ毛のクリア合焦 (二重輪郭ゴーストを生まないクリア処理)"""
        try:
            h, w = face_bgr_512.shape[:2]
            eye_y1, eye_y2 = int(h * 0.28), int(h * 0.58)
            eye_roi = face_bgr_512[eye_y1:eye_y2, :].copy()

            gaussian = cv2.GaussianBlur(eye_roi, (0, 0), 1.0)
            sharp_eye = cv2.addWeighted(eye_roi, 1.15, gaussian, -0.15, 0)
            face_bgr_512[eye_y1:eye_y2, :] = sharp_eye
            return face_bgr_512
        except Exception:
            return face_bgr_512

    def _apply_female_beauty_suite(self, face_bgr_128: np.ndarray) -> np.ndarray:
        """
        女性配信者特化ビューティースイート:
        1. 口元・アゴの影＆髭ノイズ完全除去 (デジタルコンシーラー)
        2. ふんわり血色チーク (ほんのりピンク)
        3. 血色リップティント
        """
        try:
            h, w = face_bgr_128.shape[:2]

            # 1. 口元・アゴの影・髭ノイズ完全消去 (コンシーラー・強力版)
            if self.concealer_strength > 0:
                jaw_y = int(h * 0.48)
                jaw_roi = face_bgr_128[jaw_y:h, :]
                
                # 頬の明るい肌色ベースをサンプリング
                cheek_roi = face_bgr_128[int(h*0.30):int(h*0.48), int(w*0.2):int(w*0.8)]
                base_color = cheek_roi.mean(axis=(0, 1))

                gray_jaw = cv2.cvtColor(jaw_roi, cv2.COLOR_BGR2GRAY)
                dark_shadows = np.clip((base_color.mean() - gray_jaw) / (base_color.mean() * 0.4 + 1e-5), 0.0, 1.0)
                dark_shadows = cv2.GaussianBlur(dark_shadows, (15, 15), 0)[:, :, np.newaxis]

                smooth_jaw = cv2.bilateralFilter(jaw_roi, d=9, sigmaColor=85, sigmaSpace=85)
                brightened = cv2.addWeighted(smooth_jaw, 0.65, np.full_like(smooth_jaw, base_color, dtype=np.uint8), 0.35, 0)
                
                concealed_jaw = (jaw_roi.astype(np.float32) * (1.0 - dark_shadows * self.concealer_strength) + 
                                 brightened.astype(np.float32) * (dark_shadows * self.concealer_strength)).astype(np.uint8)
                face_bgr_128[jaw_y:h, :] = concealed_jaw

            # 2. ふんわり血色チーク (両頬のほんのりピンク)
            if self.blush_tint > 0:
                blush_mask = np.zeros((h, w), dtype=np.float32)
                cv2.circle(blush_mask, (int(w * 0.28), int(h * 0.52)), int(w * 0.14), 1.0, -1)
                cv2.circle(blush_mask, (int(w * 0.72), int(h * 0.52)), int(w * 0.14), 1.0, -1)
                blush_mask = cv2.GaussianBlur(blush_mask, (21, 21), 0)[:, :, np.newaxis]

                blush_color = np.array([140, 130, 220], dtype=np.float32)
                face_bgr_128 = np.clip(
                    face_bgr_128.astype(np.float32) * (1.0 - blush_mask * self.blush_tint * 0.45) +
                    blush_color * (blush_mask * self.blush_tint * 0.45),
                    0, 255
                ).astype(np.uint8)

            return face_bgr_128
        except Exception:
            return face_bgr_128

    def _create_full_parts_mask(self, img_shape, face, kps):
        """
        目・眉・鼻・唇のインナーパーツ限定 シームレス楕円グラデーションマスク
        こめかみ・額の生え際にお面のフチや髪の影を一切残さず、本人の地肌へ100%滑らかに溶け込ませる
        """
        h, w = img_shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)

        # 5点ランドマークの中心とスケールを計算 (インナーパーツに引き締め)
        center = kps.mean(axis=0)
        box_w = np.linalg.norm(kps[0] - kps[1]) * 1.25
        box_h = np.linalg.norm(kps[:2].mean(axis=0) - kps[3:].mean(axis=0)) * 1.85

        # アゴや生え際にお面フチが出ないよう、滑らかなインナー楕円を描画
        cv2.ellipse(
            mask,
            (int(center[0]), int(center[1] + box_h * 0.08)),
            (int(box_w), int(box_h)),
            0, 0, 360, 1.0, -1
        )

        # 口元・歯の生来保護処理 (唇・歯・笑顔の動きを100%本人キープするスイッチ連動)
        if self.exclude_mouth and hasattr(face, 'landmark_2d_106') and face.landmark_2d_106 is not None:
            lmk = face.landmark_2d_106.astype(np.int32)
            mouth_indices = list(range(52, min(72, len(lmk))))
            mouth_pts = lmk[mouth_indices]
            mouth_hull = cv2.convexHull(mouth_pts)
            mouth_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mouth_mask, mouth_hull, 255)
            mouth_mask = cv2.dilate(mouth_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
            mouth_mask_blur = cv2.GaussianBlur(mouth_mask, (15, 15), 0) / 255.0
            mask = np.clip(mask * (1.0 - mouth_mask_blur), 0.0, 1.0)

        # 境界の超広域シームレス・ガウシアンフェザリング (お面のフチの物理的消滅)
        final_mask = cv2.GaussianBlur(mask, (65, 65), 0)

        return np.expand_dims(final_mask, axis=-1)

    def _detect_hand_mask_solid(self, frame: np.ndarray) -> np.ndarray:
        """
        MediaPipe Hands 手の骨格マスク (ギザギザ破綻を防ぐ滑らかなソフトフェザリング版)
        """
        h, w = frame.shape[:2]
        if self.mp_hands is None:
            return np.zeros((h, w, 1), dtype=np.float32)

        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.mp_hands.process(rgb)

            if not results.multi_hand_landmarks:
                return np.zeros((h, w, 1), dtype=np.float32)

            mask = np.zeros((h, w), dtype=np.uint8)

            for hand_landmarks in results.multi_hand_landmarks:
                pts = []
                for lm in hand_landmarks.landmark:
                    px = int(lm.x * w)
                    py = int(lm.y * h)
                    pts.append((px, py))

                # 手のひら全体の凸包
                palm_indices = [0, 1, 2, 5, 9, 13, 17]
                palm_pts = np.array([pts[i] for i in palm_indices], dtype=np.int32)
                cv2.fillConvexPoly(mask, cv2.convexHull(palm_pts), 255)

                # 指の骨格ライン (滑らかなアンチエイリアス描画)
                connections = mp.solutions.hands.HAND_CONNECTIONS
                thickness = max(14, int(w * 0.05))
                for conn in connections:
                    pt1 = pts[conn[0]]
                    pt2 = pts[conn[1]]
                    cv2.line(mask, pt1, pt2, 255, thickness=thickness, lineType=cv2.LINE_AA)

                # 指先の丸み
                radius = max(10, int(w * 0.03))
                for pt in pts:
                    cv2.circle(mask, pt, radius, 255, -1, lineType=cv2.LINE_AA)

            # ギザギザを消去する滑らかなフェザリング (ソフトブレンド)
            mask_blur = cv2.GaussianBlur(mask, (21, 21), 0)
            return (mask_blur / 255.0)[:, :, np.newaxis].astype(np.float32)
        except Exception:
            return np.zeros((h, w, 1), dtype=np.float32)

    def _drive_live_portrait_3d(self, img: np.ndarray, face, target_data: dict) -> np.ndarray:
        """
        LivePortrait 3D立体表情駆動エンジン (512px単一エンジン)
        見本写真を3D空間でリアルタイムに表情駆動させ、首の角度や笑顔に立体同期
        """
        kps = face.kps
        if self.prev_kps is not None:
            velocity = np.linalg.norm(kps - self.prev_kps)
            alpha = np.clip(0.65 + (velocity / 20.0) * 0.30, 0.65, 0.95)
            kps = self.prev_kps * (1.0 - alpha) + kps * alpha
        self.prev_kps = kps

        # 1. 256px モーション抽出用 & 512px ブレンド展開用アライメント行列
        M256, _ = cv2.estimateAffinePartial2D(kps, ARCFACE_DST_256)
        M512, _ = cv2.estimateAffinePartial2D(kps, ARCFACE_DST_512)
        if M256 is None or M512 is None:
            return img

        # 2. モーション抽出用 256x256 クロップ & ブレンド用 512x512 クロップ
        crop_img_256 = cv2.warpAffine(img, M256, (256, 256), borderMode=cv2.BORDER_REPLICATE)
        crop_rgb_256 = cv2.cvtColor(crop_img_256, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        crop_blob_256 = np.transpose(crop_rgb_256, (2, 0, 1))[np.newaxis, ...]

        crop_img_512 = cv2.warpAffine(img, M512, (512, 512), borderMode=cv2.BORDER_REPLICATE)

        # 3. カメラの3D頭部姿勢・表情モーション抽出 (256x256 入力)
        mot_input_name = self.lp_mot_session.get_inputs()[0].name
        mot_out = self.lp_mot_session.run(None, {mot_input_name: crop_blob_256})
        pitch, yaw, roll, scale, translation, expression, motion_points = mot_out[:7]

        # 4. 3D回転行列の生成
        rot = extract_euler_rotation(pitch, yaw, roll)
        source_motion_points = scale * (motion_points @ rot.T + expression) + translation

        # 5. ターゲットのキャッシュデータ取得
        feat_volume = target_data.get("lp_feature_volume")
        target_motion_points = target_data.get("lp_target_motion_points")

        # 6. LivePortrait 3D Generator 推論 (正規テンソル名マッチング)
        gen_inputs = self.lp_gen_session.get_inputs()
        input_dict = {}
        for inp in gen_inputs:
            name_lower = inp.name.lower()
            if 'feature' in name_lower:
                input_dict[inp.name] = feat_volume
            elif 'source' in name_lower:
                input_dict[inp.name] = source_motion_points
            elif 'target' in name_lower:
                input_dict[inp.name] = target_motion_points
            else:
                input_dict[inp.name] = feat_volume

        gen_out = self.lp_gen_session.run(None, input_dict)[0][0]

        # 7. 逆正規化 (512x512 BGR)
        pred_rgb = (np.transpose(gen_out, (1, 2, 0))).clip(0, 1)
        pred_bgr_512 = (pred_rgb[:, :, ::-1] * 255.0).astype(np.uint8)

        # 8. 地肌同調カラーマッチング & 美肌
        pred_bgr_512 = apply_reinhard_color_transfer(pred_bgr_512, crop_img_512)

        # 8.1. GFPGAN 超解像・目元高画質化 (スイッチ連動)
        if self.enable_gfpgan and self.gfpgan_session is not None:
            pred_bgr_512 = self._enhance_face_gfpgan(pred_bgr_512)

        # 8.2. 瞳・目元限定マイクロシャープネス
        pred_bgr_512 = self._apply_eye_micro_sharpness(pred_bgr_512)

        # 8.3. 女性配信者特化ビューティースイート (口元影・髭消しコンシーラー & ふんわり血色チーク)
        pred_bgr_512 = self._apply_female_beauty_suite(pred_bgr_512)

        # 8.4. 美肌スムージング (512px高解像度 陶器肌フル対応)
        if self.beauty_smooth > 0:
            smoothed = cv2.bilateralFilter(pred_bgr_512, d=13, sigmaColor=85, sigmaSpace=85)
            pred_bgr_512 = cv2.addWeighted(pred_bgr_512, 1.0 - self.beauty_smooth * 0.85, smoothed, self.beauty_smooth * 0.85, 0)

        # 8.5. トーンアップ美白 (透明感)
        if self.beauty_whitening > 0:
            hsv = cv2.cvtColor(pred_bgr_512, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * (1.0 + self.beauty_whitening * 0.20), 0, 255)
            pred_bgr_512 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # 8.6. シャープネス強調 (512px高精細エッジ強調)
        if self.sharpness > 1.0:
            gaussian = cv2.GaussianBlur(pred_bgr_512, (0, 0), 3.0)
            gain = (self.sharpness - 1.0) * 1.5
            pred_bgr_512 = np.clip(pred_bgr_512.astype(np.float32) + (pred_bgr_512.astype(np.float32) - gaussian.astype(np.float32)) * gain, 0, 255).astype(np.uint8)

        # 8.7. スキンブレンド (肌の血色トーンのみを本人の肌色に完全同調：パーツの二重写しブレを物理的ゼロ化)
        if self.skin_blend > 0:
            pred_lab = cv2.cvtColor(pred_bgr_512, cv2.COLOR_BGR2LAB).astype(np.float32)
            ref_lab = cv2.cvtColor(crop_img_512, cv2.COLOR_BGR2LAB).astype(np.float32)
            blend_w = float(self.skin_blend * 0.85)
            pred_lab[:, :, 1] = pred_lab[:, :, 1] * (1.0 - blend_w) + ref_lab[:, :, 1] * blend_w
            pred_lab[:, :, 2] = pred_lab[:, :, 2] * (1.0 - blend_w) + ref_lab[:, :, 2] * blend_w
            pred_bgr_512 = cv2.cvtColor(np.clip(pred_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

        # 9. 逆アフィン変換で元画像空間へ展開 (フェイスライン全体を包み込む首傾き100%自動追従マスク)
        IM512 = cv2.invertAffineTransform(M512)
        h, w = img.shape[:2]

        # フェイスライン・アゴ先・エラまでしっかり包み込む512px高解像度追従マスク
        crop_valid_mask = np.zeros((512, 512), dtype=np.float32)
        cv2.ellipse(crop_valid_mask, (256, 265), (210, 235), 0, 0, 360, 1.0, -1)

        # 口元保護がONの場合のみ口元をくり抜き
        if self.exclude_mouth:
            cv2.ellipse(crop_valid_mask, (256, 385), (75, 45), 0, 0, 360, 0.0, -1)

        crop_valid_mask = cv2.GaussianBlur(crop_valid_mask, (55, 55), 0)

        warped_swapped = cv2.warpAffine(pred_bgr_512, IM512, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        warped_valid = cv2.warpAffine(crop_valid_mask, IM512, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        warped_valid = np.expand_dims(warped_valid, axis=-1)

        # 10. 顔ミックス比率の物理的ブレンド
        effective_mix = float(np.clip(self.mix_ratio, 0.0, 1.0))
        final_parts_mask = warped_valid * effective_mix

        result = (img.astype(np.float32) * (1.0 - final_parts_mask) + warped_swapped.astype(np.float32) * final_parts_mask).astype(np.uint8)
        return result

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        start_time = time.time()
        
        if self.current_target_face is None or frame is None:
            return frame, {"fps": 0, "latency_ms": 0, "faces_detected": 0}

        try:
            faces = self.app.get(frame)
            swapped_frame = frame.copy()
            
            # 512px LivePortrait 3D 単一エンジンのみで動作 (128/256pxフォールバックは完全廃止)
            if len(faces) > 0 and self.use_live_portrait and self.lp_gen_session is not None:
                target_data = self.targets.get(self.current_target_id, {})
                if target_data.get("lp_feature_volume") is None and self.current_target_id:
                    self.select_target(self.current_target_id)
                    target_data = self.targets.get(self.current_target_id, {})

                if target_data.get("lp_feature_volume") is not None:
                    for face in faces:
                        swapped_frame = self._drive_live_portrait_3d(swapped_frame, face, target_data)

            # 12. 手のひら・指のオクルージョン保護
            if self.enable_face_parser and self.mp_hands is not None:
                hand_mask = self._detect_hand_mask_solid(frame)
                if np.any(hand_mask > 0.05):
                    swapped_frame = (swapped_frame.astype(np.float32) * (1.0 - hand_mask) + frame.astype(np.float32) * hand_mask).astype(np.uint8)

        except Exception as e:
            print(f"[AI Pipeline エラー] {e}")
            swapped_frame = frame
            faces = []

        now = time.time()
        latency_ms = (now - start_time) * 1000
        fps = 1.0 / (now - self.last_frame_time) if (now - self.last_frame_time) > 0 else 0
        self.last_frame_time = now

        meta = {
            "latency_ms": round(latency_ms, 1),
            "fps": round(fps, 1),
            "faces_detected": len(faces)
        }
        return swapped_frame, meta
