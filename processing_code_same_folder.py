# ============================================================
# TMflow 前處理參數最佳化系統 - 單一資料夾圖片版本
# 路徑版本：
# C:\Users\Yuan-Shuo.Liu\Desktop\tmflow_param_optimizer
# ============================================================
#
# 適用資料結構：
#
# tmflow_param_optimizer/
# ├── dataset/                  ← 舊版資料夾，可保留不用動
# ├── dataset_all_image/        ← 本版本會讀取這個資料夾
# │   ├── image_001.jpg
# │   ├── image_002.jpg
# │   ├── image_003.jpg
# │   └── ...
# ├── outputs/
# └── processing_code.py
#
# 功能：
# 1. 直接讀取 dataset_all_image 資料夾內所有圖片
# 2. 依照檔名排序
# 3. 一張圖片完整跑完 baseline + n_trials 後，再換下一張
# 4. Baseline 使用完全原圖，不做任何前處理
# 5. Trial 使用 Optuna 產生前處理參數
# 6. 套用 Gamma / CLAHE / Sharpen
# 7. 使用 MockScoreProvider 產生假分數
# 8. 輸出 processed_images、best_images、full_trials.csv、best_results.csv
#
# 注意：
# 目前分數仍然是假的 Mock Score。
# 未來要接 App / TMflow 時，只需要修改 AppScoreProvider。
# ============================================================


from pathlib import Path
from datetime import datetime
from typing import Dict, List
import random
import json

import cv2
import numpy as np
import pandas as pd
import optuna
from tqdm import tqdm


# ============================================================
# 1. 基本路徑設定
# ============================================================

# 你的專案根目錄
PROJECT_ROOT = Path(r"C:\Users\Yuan-Shuo.Liu\Desktop\tmflow_param_optimizer")

# 圖片資料夾：本版本改成讀取 dataset_all_image
DATASET_DIR = PROJECT_ROOT / "dataset_all_image"

# 輸出資料夾
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# 支援的圖片格式
SUPPORTED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]


# ============================================================
# 2. 最佳化設定
# ============================================================

# 每張圖片要跑幾次 trial
# 第一次測試建議先用 5
# 確定流程正常後可以改成 30 或 50
N_TRIALS = 5

# Sampler 選擇
# random：第一版建議使用，方便 debug
# tpe：第二版可以使用，搜尋效率較高
# gp：進階版，比較接近 Bayesian Optimization
SAMPLER_TYPE = "random"  # options: "random", "tpe", "gp"

# 固定 seed，讓結果比較可重現
RANDOM_SEED = 42

# 分數範圍
# 目前先維持 0~1
# 如果未來 App 回傳是 0~100，再把 SCORE_MAX 改成 100.0
SCORE_MIN = 0.0
SCORE_MAX = 1.0


# ============================================================
# 3. 前處理參數範圍
# ============================================================

PARAM_RANGES = {
    "gamma": (0.75, 1.35),
    "clahe_clip_limit": (1.0, 3.0),
    "sharpen_amount": (0.0, 1.0),
}


# ============================================================
# 4. Baseline 設定
# ============================================================
# Baseline 直接使用完全原圖，不做任何前處理。
# ============================================================

BASELINE_MODE = "raw_image"


# ============================================================
# 5. 建立輸出資料夾
# ============================================================

def create_run_dir(output_dir: Path) -> Path:
    """
    功能：
    每次執行建立一個新的 run 資料夾，避免覆蓋舊結果。
    """

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    return run_dir


def save_config_snapshot(run_dir: Path):
    """
    功能：
    儲存本次執行的設定。
    """

    config_dict = {
        "project_root": str(PROJECT_ROOT),
        "dataset_dir": str(DATASET_DIR),
        "output_dir": str(OUTPUT_DIR),
        "data_format": "single_folder_multiple_images",
        "n_trials": N_TRIALS,
        "sampler_type": SAMPLER_TYPE,
        "random_seed": RANDOM_SEED,
        "param_ranges": PARAM_RANGES,
        "baseline_mode": BASELINE_MODE,
        "score_min": SCORE_MIN,
        "score_max": SCORE_MAX,
    }

    config_path = run_dir / "config_snapshot.json"

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=4, ensure_ascii=False)


# ============================================================
# 6. 讀取 dataset_all_image：單一資料夾多張圖片版本
# ============================================================

def load_image_cases_from_single_folder(
    dataset_dir: Path,
    supported_extensions: List[str]
) -> List[Dict]:
    """
    功能：
    直接掃描 dataset_all_image 資料夾內的所有圖片。

    現在不再要求：
    dataset/case_001/image.jpg

    而是改成：
    dataset_all_image/image_001.jpg
    dataset_all_image/image_002.jpg
    dataset_all_image/image_003.jpg

    輸出：
    cases list，每張圖片會被視為一個 case。

    每個 case 包含：
    - case_id：使用圖片檔名，不含副檔名
    - image_path：圖片完整路徑
    - valid：是否有效
    - error：錯誤訊息
    """

    cases = []

    if not dataset_dir.exists():
        raise FileNotFoundError(f"找不到 dataset_all_image 資料夾：{dataset_dir}")

    image_files = [
        p for p in dataset_dir.iterdir()
        if p.is_file() and p.suffix.lower() in supported_extensions
    ]

    image_files = sorted(image_files, key=lambda p: p.name.lower())

    if len(image_files) == 0:
        raise FileNotFoundError(f"dataset_all_image 資料夾內沒有找到支援格式的圖片：{dataset_dir}")

    for image_path in image_files:
        case_id = image_path.stem

        image = cv2.imread(str(image_path))

        if image is None:
            cases.append({
                "case_id": case_id,
                "image_path": str(image_path),
                "valid": False,
                "error": "圖片無法被 OpenCV 讀取"
            })
            continue

        cases.append({
            "case_id": case_id,
            "image_path": str(image_path),
            "valid": True,
            "error": ""
        })

    return cases


# ============================================================
# 7. 影像前處理功能
# ============================================================

def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """
    功能：
    套用 Gamma Correction。

    目的：
    調整整體亮度曲線。
    """

    gamma = max(gamma, 1e-6)
    inv_gamma = 1.0 / gamma

    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255
        for i in range(256)
    ]).astype("uint8")

    return cv2.LUT(image, table)


def apply_clahe(image: np.ndarray, clip_limit: float) -> np.ndarray:
    """
    功能：
    套用 CLAHE 局部對比增強。

    目的：
    改善局部光源不均或局部特徵不明顯。
    """

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l_channel)
    enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))

    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def apply_sharpen(image: np.ndarray, amount: float) -> np.ndarray:
    """
    功能：
    套用 Unsharp Mask 銳化。

    目的：
    強化邊緣與局部特徵。
    """

    if amount <= 0:
        return image

    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0)

    sharpened = cv2.addWeighted(
        image,
        1.0 + amount,
        blurred,
        -amount,
        0
    )

    return np.clip(sharpened, 0, 255).astype(np.uint8)


def preprocess_image(
    image: np.ndarray,
    gamma: float,
    clahe_clip_limit: float,
    sharpen_amount: float
) -> np.ndarray:
    """
    功能：
    把 Optuna 產生的參數實際套用到圖片上。

    流程：
    原圖
    → Gamma Correction
    → CLAHE
    → Sharpen
    → 處理後圖片

    注意：
    Baseline 不會走這個函式。
    Baseline 會直接使用原圖。
    """

    processed = image.copy()

    processed = apply_gamma(processed, gamma)
    processed = apply_clahe(processed, clahe_clip_limit)
    processed = apply_sharpen(processed, sharpen_amount)

    return processed


# ============================================================
# 8. Score Provider
# ============================================================

class MockScoreProvider:
    """
    功能：
    暫時產生假分數，用來測試整個 pipeline。

    注意：
    這裡的分數沒有實際意義。
    未來要換成 AppScoreProvider。
    """

    def __init__(self, seed: int = 42):
        random.seed(seed)

    def get_score(self, image_path: str) -> Dict:
        fake_score = random.uniform(0.5, 0.95)

        return {
            "score": fake_score,
            "status": "success",
            "x": None,
            "y": None,
            "message": "mock score，僅用於測試流程"
        }


class AppScoreProvider:
    """
    功能：
    未來用來連接外部 App / TMflow，取得真實 confidence score。

    這裡目前先空著。
    等另一位同事確認 Python 如何連接 App 後，再回來實作。

    未來建議回傳格式：
    {
        "score": 0.91,
        "status": "success",
        "x": 153.8,
        "y": 145.6,
        "message": ""
    }
    """

    def get_score(self, image_path: str) -> Dict:
        # =====================================================
        # TODO：未來要在這裡接外部 App / TMflow
        # =====================================================
        # 可能做法：
        # 1. 呼叫外部 exe
        # 2. 呼叫本機 API
        # 3. 透過 socket / HTTP
        # 4. 讓 App 輸出 json / csv，再由 Python 讀取
        # =====================================================

        raise NotImplementedError("AppScoreProvider 尚未實作，目前請先使用 MockScoreProvider。")


# ============================================================
# 9. 建立 Optuna Sampler
# ============================================================

def create_sampler(sampler_type: str, seed: int):
    """
    功能：
    根據 SAMPLER_TYPE 建立不同的 Optuna sampler。

    random：
    第一版建議使用，最好 debug。

    tpe：
    第二版可使用，搜尋效率通常較高。

    gp：
    進階版，比較接近 Bayesian Optimization。
    """

    sampler_type = sampler_type.lower()

    if sampler_type == "random":
        return optuna.samplers.RandomSampler(seed=seed)

    if sampler_type == "tpe":
        return optuna.samplers.TPESampler(seed=seed)

    if sampler_type == "gp":
        return optuna.samplers.GPSampler(seed=seed)

    raise ValueError(f"不支援的 sampler type：{sampler_type}")


# ============================================================
# 10. 檔名安全處理
# ============================================================

def sanitize_case_id(case_id: str) -> str:
    """
    功能：
    避免圖片檔名裡有特殊字元，導致輸出資料夾或檔案名稱出問題。

    只保留：
    - 英文
    - 數字
    - 底線
    - 橫線
    """

    safe_chars = []

    for ch in case_id:
        if ch.isalnum() or ch in ["_", "-"]:
            safe_chars.append(ch)
        else:
            safe_chars.append("_")

    safe_id = "".join(safe_chars)

    if safe_id.strip("_") == "":
        safe_id = "image_case"

    return safe_id


# ============================================================
# 11. Optimizer 主體
# ============================================================

class ImageOptimizer:
    """
    功能：
    對每張圖片執行最佳化。

    每張圖流程：
    1. 讀取圖片
    2. Baseline 原圖評分
    3. 建立 Optuna study
    4. 執行多次 trial
    5. 每次 trial：
       - 產生參數
       - 套用影像前處理
       - 儲存 processed image
       - 呼叫 score provider 取得分數
       - 記錄 trial
    6. 選出最佳結果
    """

    def __init__(
        self,
        score_provider,
        run_output_dir: Path,
    ):
        self.score_provider = score_provider
        self.run_output_dir = run_output_dir

        self.processed_dir = run_output_dir / "processed_images"
        self.best_dir = run_output_dir / "best_images"
        self.results_dir = run_output_dir / "results"
        self.logs_dir = run_output_dir / "logs"

        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.best_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.full_trial_records = []
        self.best_records = []
        self.failed_records = []

    def is_valid_score(self, score) -> bool:
        """
        功能：
        檢查 score 是否有效。
        """

        if score is None:
            return False

        try:
            score = float(score)
        except (TypeError, ValueError):
            return False

        if score < SCORE_MIN or score > SCORE_MAX:
            return False

        return True

    def record_trial(
        self,
        case_id: str,
        original_image_name: str,
        trial_id,
        params: Dict,
        score,
        status: str,
        message: str,
        processed_image_path: str,
        is_baseline: bool = False,
    ):
        """
        功能：
        記錄每一次 trial。
        """

        self.full_trial_records.append({
            "case_id": case_id,
            "original_image_name": original_image_name,
            "trial_id": trial_id,
            "is_baseline": is_baseline,
            "gamma": params.get("gamma"),
            "clahe_clip_limit": params.get("clahe_clip_limit"),
            "sharpen_amount": params.get("sharpen_amount"),
            "score": score,
            "status": status,
            "message": message,
            "processed_image_path": processed_image_path,
        })

    def optimize_case(self, case_id: str, image_path: str):
        """
        功能：
        對單一圖片進行最佳化。
        """

        original_image_name = Path(image_path).name
        safe_case_id = sanitize_case_id(case_id)

        image = cv2.imread(image_path)

        if image is None:
            error_msg = "圖片無法讀取"
            self.failed_records.append({
                "case_id": safe_case_id,
                "original_image_name": original_image_name,
                "image_path": image_path,
                "stage": "read_image",
                "error": error_msg,
            })
            return

        case_processed_dir = self.processed_dir / safe_case_id
        case_processed_dir.mkdir(parents=True, exist_ok=True)

        # ----------------------------------------------------
        # Step 1：Baseline 原圖評分
        # ----------------------------------------------------
        # Baseline 直接使用原圖，不套用任何前處理。
        # ----------------------------------------------------

        baseline_image = image.copy()

        baseline_path = case_processed_dir / "baseline_raw_image.jpg"
        cv2.imwrite(str(baseline_path), baseline_image)

        try:
            baseline_result = self.score_provider.get_score(str(baseline_path))
            baseline_score = baseline_result.get("score", None)
            baseline_status = baseline_result.get("status", "unknown")
            baseline_message = baseline_result.get("message", "")
        except Exception as e:
            baseline_score = None
            baseline_status = "failed"
            baseline_message = f"baseline score provider error: {e}"

        baseline_params_for_log = {
            "gamma": None,
            "clahe_clip_limit": None,
            "sharpen_amount": None,
        }

        self.record_trial(
            case_id=safe_case_id,
            original_image_name=original_image_name,
            trial_id="baseline",
            params=baseline_params_for_log,
            score=baseline_score,
            status=baseline_status,
            message=baseline_message,
            processed_image_path=str(baseline_path),
            is_baseline=True,
        )

        # ----------------------------------------------------
        # Step 2：建立 Optuna Study
        # ----------------------------------------------------

        sampler = create_sampler(SAMPLER_TYPE, RANDOM_SEED)

        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
            study_name=f"study_{safe_case_id}"
        )

        # ----------------------------------------------------
        # Step 3：定義 objective function
        # ----------------------------------------------------

        def objective(trial):
            """
            這是 Optuna 每次 trial 會執行的函式。
            """

            gamma = trial.suggest_float(
                "gamma",
                PARAM_RANGES["gamma"][0],
                PARAM_RANGES["gamma"][1]
            )

            clahe_clip_limit = trial.suggest_float(
                "clahe_clip_limit",
                PARAM_RANGES["clahe_clip_limit"][0],
                PARAM_RANGES["clahe_clip_limit"][1]
            )

            sharpen_amount = trial.suggest_float(
                "sharpen_amount",
                PARAM_RANGES["sharpen_amount"][0],
                PARAM_RANGES["sharpen_amount"][1]
            )

            params = {
                "gamma": gamma,
                "clahe_clip_limit": clahe_clip_limit,
                "sharpen_amount": sharpen_amount,
            }

            processed = preprocess_image(
                image,
                gamma=gamma,
                clahe_clip_limit=clahe_clip_limit,
                sharpen_amount=sharpen_amount
            )

            trial_image_path = case_processed_dir / f"trial_{trial.number:04d}.jpg"
            cv2.imwrite(str(trial_image_path), processed)

            try:
                score_result = self.score_provider.get_score(str(trial_image_path))
                status = score_result.get("status", "unknown")
                score = score_result.get("score", None)
                message = score_result.get("message", "")
            except Exception as e:
                status = "failed"
                score = None
                message = f"score provider error: {e}"

            self.record_trial(
                case_id=safe_case_id,
                original_image_name=original_image_name,
                trial_id=trial.number,
                params=params,
                score=score,
                status=status,
                message=message,
                processed_image_path=str(trial_image_path),
                is_baseline=False,
            )

            if status != "success" or not self.is_valid_score(score):
                raise optuna.exceptions.TrialPruned()

            return float(score)

        # ----------------------------------------------------
        # Step 4：執行最佳化
        # ----------------------------------------------------

        try:
            study.optimize(objective, n_trials=N_TRIALS)
        except Exception as e:
            self.failed_records.append({
                "case_id": safe_case_id,
                "original_image_name": original_image_name,
                "image_path": image_path,
                "stage": "study_optimize",
                "error": str(e),
            })

        # ----------------------------------------------------
        # Step 5：整理最佳結果
        # ----------------------------------------------------

        completed_trials = [
            t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
        ]

        if len(completed_trials) == 0:
            error_msg = "沒有任何成功完成的 trial"
            self.failed_records.append({
                "case_id": safe_case_id,
                "original_image_name": original_image_name,
                "image_path": image_path,
                "stage": "best_result",
                "error": error_msg,
            })

            self.best_records.append({
                "case_id": safe_case_id,
                "original_image_name": original_image_name,
                "baseline_score": baseline_score,
                "best_score": None,
                "improvement": None,
                "best_gamma": None,
                "best_clahe_clip_limit": None,
                "best_sharpen_amount": None,
                "best_trial_number": None,
                "best_image_path": None,
                "status": "failed",
                "error": error_msg,
            })
            return

        best_params = study.best_params
        best_score = study.best_value
        best_trial_number = study.best_trial.number

        best_trial_image = case_processed_dir / f"trial_{best_trial_number:04d}.jpg"
        best_image_path = self.best_dir / f"{safe_case_id}_best.jpg"

        if best_trial_image.exists():
            best_img = cv2.imread(str(best_trial_image))
            cv2.imwrite(str(best_image_path), best_img)

        improvement = None
        if self.is_valid_score(baseline_score):
            improvement = best_score - float(baseline_score)

        self.best_records.append({
            "case_id": safe_case_id,
            "original_image_name": original_image_name,
            "baseline_score": baseline_score,
            "best_score": best_score,
            "improvement": improvement,
            "best_gamma": best_params.get("gamma"),
            "best_clahe_clip_limit": best_params.get("clahe_clip_limit"),
            "best_sharpen_amount": best_params.get("sharpen_amount"),
            "best_trial_number": best_trial_number,
            "best_image_path": str(best_image_path),
            "status": "success",
            "error": "",
        })

    def save_results(self):
        """
        功能：
        儲存所有結果。
        """

        full_trials_df = pd.DataFrame(self.full_trial_records)
        best_results_df = pd.DataFrame(self.best_records)
        failed_df = pd.DataFrame(self.failed_records)

        full_trials_df.to_csv(self.results_dir / "full_trials.csv", index=False)
        best_results_df.to_csv(self.results_dir / "best_results.csv", index=False)

        if len(failed_df) > 0:
            failed_df.to_csv(self.logs_dir / "failed_cases.csv", index=False)


# ============================================================
# 12. 主程式
# ============================================================

def main():
    print("===================================")
    print("TMflow 前處理參數最佳化流程開始")
    print("資料格式：dataset_all_image 單一資料夾內多張圖片")
    print("===================================")

    # 確認專案資料夾存在
    if not PROJECT_ROOT.exists():
        raise FileNotFoundError(f"找不到專案資料夾：{PROJECT_ROOT}")

    # 確認 dataset_all_image 存在
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"找不到 dataset_all_image 資料夾：{DATASET_DIR}")

    # 建立輸出 run 資料夾
    run_dir = create_run_dir(OUTPUT_DIR)
    save_config_snapshot(run_dir)

    print(f"專案資料夾：{PROJECT_ROOT}")
    print(f"資料集資料夾：{DATASET_DIR}")
    print(f"本次輸出資料夾：{run_dir}")

    # 讀取 dataset_all_image 裡的所有圖片
    cases = load_image_cases_from_single_folder(
        DATASET_DIR,
        SUPPORTED_EXTENSIONS
    )

    valid_cases = [c for c in cases if c["valid"]]
    invalid_cases = [c for c in cases if not c["valid"]]

    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    if invalid_cases:
        pd.DataFrame(invalid_cases).to_csv(
            logs_dir / "dataset_validation_failed_cases.csv",
            index=False
        )

    print(f"總共找到圖片數量：{len(cases)}")
    print(f"有效圖片數量：{len(valid_cases)}")
    print(f"無效圖片數量：{len(invalid_cases)}")

    if len(valid_cases) == 0:
        print("沒有任何有效圖片，程式結束。")
        return

    # --------------------------------------------------------
    # 目前先使用 MockScoreProvider
    # 未來接 App 時，改成 AppScoreProvider()
    # --------------------------------------------------------

    score_provider = MockScoreProvider(seed=RANDOM_SEED)

    # TODO：未來 App 接好後，改成這行
    # score_provider = AppScoreProvider()

    optimizer = ImageOptimizer(
        score_provider=score_provider,
        run_output_dir=run_dir,
    )

    # 這裡會一張一張跑：
    # 第一張圖片 baseline + N_TRIALS 完成後，才換第二張圖片
    for case in tqdm(valid_cases, desc="正在逐張最佳化圖片"):
        optimizer.optimize_case(
            case_id=case["case_id"],
            image_path=case["image_path"]
        )

    optimizer.save_results()

    print("===================================")
    print("最佳化流程完成")
    print(f"結果已儲存至：{run_dir}")
    print("===================================")


if __name__ == "__main__":
    main()