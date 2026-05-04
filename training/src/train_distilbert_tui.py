import os
import sys
import threading
import time
from typing import Dict, Any, Callable, Optional

try:
    import curses
    CURSES_AVAILABLE = True
except ImportError:
    CURSES_AVAILABLE = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.config import (
    BATCH_SIZE,
    EVAL_DIR,
    EXPERIMENTS_DIR,
    FIXED_EVAL_SAMPLES,
    FP16,
    GENERATE_PLOTS,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    LOG_DIR,
    LOGGING_STEPS,
    MAX_TRAIN_SAMPLES,
    MODEL_NAME_DISTILBERT,
    MODEL_OUTPUT_DIR_DISTILBERT,
    NUM_EPOCHS,
    NUM_WORKERS,
    PLOT_DIR,
    QUALITY_GATES,
    RANDOM_SEED,
    SAVE_STEPS,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    WEIGHT_DECAY,
)


TRAINING_PARAMS = {
    "epochs": {"value": NUM_EPOCHS, "min": 1, "max": 100, "step": 1, "label": "Epochs"},
    "batch_size": {"value": BATCH_SIZE, "min": 4, "max": 128, "step": 4, "label": "Batch Size"},
    "learning_rate": {"value": LEARNING_RATE, "min": 1e-6, "max": 1e-2, "step": 1e-5, "label": "Learning Rate"},
    "weight_decay": {"value": WEIGHT_DECAY, "min": 0.0, "max": 0.5, "step": 0.01, "label": "Weight Decay"},
    "max_train_samples": {"value": MAX_TRAIN_SAMPLES, "min": 1000, "max": 500000, "step": 1000, "label": "Max Train Samples"},
    "warmup_steps": {"value": 500, "min": 0, "max": 5000, "step": 100, "label": "Warmup Steps"},
}

training_active = False
training_complete = False
training_error = None
training_metrics = None
log_lines = []
log_lock = threading.Lock()


class LogCapture:
    def __init__(self, callback: Callable[[str], None]):
        self.callback = callback
        self._original_write = sys.stdout.write

    def write(self, text: str):
        self._original_write(text)
        for line in text.splitlines():
            if line.strip():
                self.callback(line)

    def flush(self):
        self._original_flush = sys.stdout.flush


def capture_logs():
    log_capture = LogCapture(lambda line: _add_log(line))
    sys.stdout = log_capture
    return log_capture


def _add_log(line: str):
    with log_lock:
        log_lines.append(line)
        if len(log_lines) > 100:
            log_lines.pop(0)


def get_recent_logs(count: int = 20) -> list:
    with log_lock:
        return log_lines[-count:]


def run_training_with_params(params: Dict[str, Any]) -> Dict[str, Any]:
    global training_active, training_complete, training_error, training_metrics

    training_active = True
    training_complete = False
    training_error = None
    training_metrics = None

    import json
    import random as random_module
    from datetime import datetime
    import numpy as np
    import torch
    from sklearn.metrics import f1_score, precision_score, recall_score
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )
    from models.data import load_training_data, tokenize_function
    from models.quality_gates import compute_per_class_recall, evaluate_quality_gates
    from models.experiment_tracking import finalize_experiment_run, start_experiment_run
    from models.evaluation import create_or_load_fixed_eval_indices
    from models.callbacks import ProgressCallback, TrainingMonitor
    from models.viz import generate_visualizations

    log_capture = capture_logs()

    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        os.makedirs(MODEL_OUTPUT_DIR_DISTILBERT, exist_ok=True)
        os.makedirs(LOG_DIR, exist_ok=True)
        os.makedirs(PLOT_DIR, exist_ok=True)

        print(f"\n{'=' * 60}")
        print("smtpBERT DistilBERT Training Started")
        print(f"{'=' * 60}")
        print(f"Epochs: {params['epochs']}")
        print(f"Batch Size: {params['batch_size']}")
        print(f"Learning Rate: {params['learning_rate']}")
        print(f"Weight Decay: {params['weight_decay']}")
        print(f"Max Train Samples: {params['max_train_samples']}")
        print(f"{'=' * 60}\n")

        if torch.cuda.is_available():
            print(f"Device: cuda ({torch.cuda.get_device_name(0)})")
        else:
            print("Device: cpu")

        train_dataset, test_dataset = load_training_data(TRAIN_DATA_PATH, TEST_DATA_PATH)

        eval_indices_file = os.path.join(EVAL_DIR, "fixed_eval_indices.json")
        eval_indices = create_or_load_fixed_eval_indices(
            labels=[int(sample["label"]) for sample in test_dataset],
            output_path=eval_indices_file,
            max_samples=FIXED_EVAL_SAMPLES,
            seed=RANDOM_SEED,
        )
        if eval_indices:
            test_dataset = test_dataset.select(eval_indices)

        if params["max_train_samples"] and len(train_dataset) > params["max_train_samples"]:
            print(f"\n[DATA] Sampling {params['max_train_samples']} training samples...")
            labels = [d["label"] for d in train_dataset]
            sampled_indices = []
            samples_per_class = params["max_train_samples"] // 4
            for class_label in range(4):
                class_indices = [i for i, l in enumerate(labels) if l == class_label]
                random_module.seed(RANDOM_SEED)
                sampled = random_module.sample(class_indices, min(samples_per_class, len(class_indices)))
                sampled_indices.extend(sampled)
            random_module.shuffle(sampled_indices)
            train_dataset = train_dataset.select(sampled_indices)

        run_context = start_experiment_run(
            experiments_dir=EXPERIMENTS_DIR,
            run_type="training",
            model_name="distilbert",
            config={
                "model_name": MODEL_NAME_DISTILBERT,
                "num_epochs": params["epochs"],
                "batch_size": params["batch_size"],
                "learning_rate": params["learning_rate"],
                "max_train_samples": params["max_train_samples"],
                "fixed_eval_samples": FIXED_EVAL_SAMPLES,
                "seed": RANDOM_SEED,
            },
            dataset={
                "train_path": TRAIN_DATA_PATH,
                "test_path": TEST_DATA_PATH,
                "train_samples": len(train_dataset),
                "eval_samples": len(test_dataset),
            },
        )

        print("\n[MODEL] Loading tokenizer and model...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_DISTILBERT)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME_DISTILBERT, num_labels=4
        )

        print("[MODEL] Tokenizing datasets...")
        tokenized_train = train_dataset.map(
            lambda x: tokenize_function(x, tokenizer), batched=True, remove_columns=["url"]
        )
        tokenized_test = test_dataset.map(
            lambda x: tokenize_function(x, tokenizer), batched=True, remove_columns=["url"]
        )
        tokenized_train = tokenized_train.rename_column("label", "labels")
        tokenized_test = tokenized_test.rename_column("label", "labels")

        data_collator = DataCollatorWithPadding(tokenizer)

        training_args = TrainingArguments(
            output_dir=MODEL_OUTPUT_DIR_DISTILBERT,
            num_train_epochs=params["epochs"],
            per_device_train_batch_size=params["batch_size"],
            per_device_eval_batch_size=params["batch_size"],
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            learning_rate=params["learning_rate"],
            weight_decay=params["weight_decay"],
            logging_dir=os.path.join(LOG_DIR, "runs"),
            logging_steps=LOGGING_STEPS,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            save_steps=SAVE_STEPS,
            save_total_limit=2,
            load_best_model_at_end=False,
            fp16=FP16 and torch.cuda.is_available(),
            dataloader_num_workers=NUM_WORKERS,
            report_to="none",
            seed=RANDOM_SEED,
            warmup_steps=params["warmup_steps"],
            max_grad_norm=1.0,
        )

        monitor = TrainingMonitor()
        progress_callback = ProgressCallback(monitor)
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_test,
            data_collator=data_collator,
            compute_metrics=lambda eval_pred: {
                "accuracy": float((np.argmax(eval_pred[0], axis=-1) == eval_pred[1]).mean()),
                "precision": float(precision_score(eval_pred[1], np.argmax(eval_pred[0], axis=-1), average="weighted", zero_division=0)),
                "recall": float(recall_score(eval_pred[1], np.argmax(eval_pred[0], axis=-1), average="weighted", zero_division=0)),
                "f1": float(f1_score(eval_pred[1], np.argmax(eval_pred[0], axis=-1), average="weighted", zero_division=0)),
            },
            callbacks=[progress_callback],
        )

        print("\n[TRAIN] Starting training...")
        train_result = trainer.train()
        eval_results = trainer.evaluate()

        prediction_output = trainer.predict(tokenized_test)
        y_true = prediction_output.label_ids
        y_pred = np.argmax(prediction_output.predictions, axis=-1)
        per_class_recall = compute_per_class_recall(y_true, y_pred, num_classes=4)
        quality_gate_result = evaluate_quality_gates(per_class_recall, QUALITY_GATES)

        print("\n" + "=" * 60)
        print("TRAINING RESULTS")
        print("=" * 60)
        print(f"Training Loss: {train_result.training_loss:.4f}")
        print(f"Evaluation Accuracy: {eval_results['eval_accuracy']:.4f}")
        print(f"Evaluation F1: {eval_results.get('eval_f1', 0):.4f}")
        print(f"Quality Gates Passed: {quality_gate_result['passed']}")
        print("=" * 60)

        trainer.save_model(MODEL_OUTPUT_DIR_DISTILBERT)
        tokenizer.save_pretrained(MODEL_OUTPUT_DIR_DISTILBERT)

        training_metrics = {
            "model_name": MODEL_NAME_DISTILBERT,
            "train_samples": len(train_dataset),
            "test_samples": len(test_dataset),
            "num_epochs": params["epochs"],
            "batch_size": params["batch_size"],
            "learning_rate": params["learning_rate"],
            "weight_decay": params["weight_decay"],
            "train_loss": train_result.training_loss,
            "eval_accuracy": eval_results["eval_accuracy"],
            "eval_loss": eval_results["eval_loss"],
            "eval_f1": eval_results.get("eval_f1", 0.0),
            "per_class_recall": per_class_recall,
            "quality_gates": quality_gate_result,
            "deployment_recommended": quality_gate_result["passed"],
            "training_time": train_result.metrics.get("train_runtime", 0.0),
        }

        metrics_file = os.path.join(MODEL_OUTPUT_DIR_DISTILBERT, "training_metrics.json")
        with open(metrics_file, "w") as f:
            json.dump(training_metrics, f, indent=2)

        finalize_experiment_run(
            run_context=run_context,
            status="accepted" if quality_gate_result["passed"] else "rejected",
            metrics=training_metrics,
            quality_gates=quality_gate_result,
            artifacts=[metrics_file, MODEL_OUTPUT_DIR_DISTILBERT],
        )

        if GENERATE_PLOTS:
            generate_visualizations(training_metrics, None)

        training_complete = True
        return training_metrics

    except Exception as e:
        import traceback
        training_error = f"{e}\n{traceback.format_exc()}"
        print(f"\n[ERROR] Training failed: {e}")
        return None
    finally:
        training_active = False
        sys.stdout = sys.__stdout__


def launch_training_thread(params: Dict[str, Any]):
    thread = threading.Thread(target=run_training_with_params, args=(params,))
    thread.daemon = True
    thread.start()


def select_params_interactive() -> Dict[str, Any]:
    selected = {}
    current_values = {k: v["value"] for k, v in TRAINING_PARAMS.items()}

    while True:
        print("\n" + "=" * 60)
        print("smtpBERT DistilBERT Training - Parameter Selection")
        print("=" * 60)
        print("\nConfigured Parameters:")
        for i, (key, param) in enumerate(TRAINING_PARAMS.items(), 1):
            val = current_values[key]
            if key == "learning_rate":
                print(f"  {i}. {param['label']}: {val:.2e}")
            elif key == "max_train_samples":
                print(f"  {i}. {param['label']}: {val:,}" if val else f"  {i}. {param['label']}: All samples")
            else:
                print(f"  {i}. {param['label']}: {val}")
        print("\n  0. Start Training")
        print("  q. Quit")

        try:
            choice = input("\nSelect parameter to modify (1-7), 0 to start, q to quit: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nExiting...")
            sys.exit(0)

        if choice == 'q':
            sys.exit(0)
        elif choice == '0':
            return current_values
        elif choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(TRAINING_PARAMS):
                key = list(TRAINING_PARAMS.keys())[idx]
                param = TRAINING_PARAMS[key]
                print(f"\nModifying: {param['label']}")
                print(f"Range: {param['min']} - {param['max']}")
                print(f"Current value: {param['value']}")
                new_val_str = input(f"Enter new value: ").strip()
                if new_val_str.lower() in ['q', 'quit', 'exit']:
                    continue
                try:
                    new_val = float(new_val_str)
                    if param['min'] <= new_val <= param['max']:
                        current_values[key] = new_val
                        print(f"  Updated {param['label']} to {new_val}")
                    else:
                        print(f"  Value must be between {param['min']} and {param['max']}")
                except ValueError:
                    print("  Invalid number entered")


def run_live_monitor():
    print("\n" + "=" * 60)
    print("Training in progress... Press Ctrl+C to cancel")
    print("=" * 60)

    try:
        while training_active or not training_complete:
            logs = get_recent_logs(5)
            if logs:
                print("\n--- Recent Logs ---")
                for line in logs[-5:]:
                    print(line)

            if training_complete:
                print("\n" + "=" * 60)
                print("TRAINING COMPLETE!")
                print("=" * 60)
                break

            if training_error:
                print("\n" + "=" * 60)
                print("TRAINING ERROR!")
                print("=" * 60)
                print(training_error)
                break

            time.sleep(5)
    except KeyboardInterrupt:
        print("\n\nTraining monitor stopped.")


def main():
    print("\n" + "=" * 60)
    print("smtpBERT DistilBERT Training TUI")
    print("=" * 60)
    print("\nInteractive parameter selection for model training.")
    print("Defaults loaded from config.py")
    print("\n" + "=" * 60)

    params = select_params_interactive()

    print("\n" + "=" * 60)
    print("Starting Training with Parameters:")
    print("=" * 60)
    for k, v in params.items():
        print(f"  {k}: {v}")
    print("=" * 60)

    confirm = input("\nStart training? (y/n): ").strip().lower()
    if confirm != 'y':
        print("Training cancelled.")
        return

    launch_training_thread(params)

    run_live_monitor()


if __name__ == "__main__":
    main()