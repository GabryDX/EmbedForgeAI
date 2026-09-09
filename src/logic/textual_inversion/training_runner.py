import threading
import traceback
import logging


class TrainingRunner:
    def __init__(self, trainer_cls, args, callbacks):
        """
        trainer_cls: The class to instantiate for training (e.g., TextualInversionTrainer)
        args: Namespace or object with training parameters
        callbacks: dict with optional keys: 'on_status', 'on_progress', 'on_log', 'on_image', 'on_complete', 'on_error'
        """
        self.trainer_cls = trainer_cls
        self.args = args
        self.callbacks = callbacks or {}
        self._should_stop = False
        self._thread = None

    def run(self):
        if self.is_running():
            raise RuntimeError("Training is already running.")
        self._should_stop = False
        self._thread = threading.Thread(target=self._train_thread, daemon=True)
        self._thread.start()

    def stop(self):
        # Signal the training loop to stop as soon as possible
        self._should_stop = True

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def _train_thread(self):
        trainer_initialized = False
        try:
            trainer = self.trainer_cls(self.args)
            trainer_initialized = True
            # Call the trainer's train method with callbacks and stop flag
            trainer.train(
                callbacks=self.callbacks,
                should_stop=lambda: self._should_stop,
            )
        except Exception:
            # trainer.train already emitted on_error if training had started.
            # Only emit on_error here if initialization failed before train() was reached.
            if not trainer_initialized:
                err = traceback.format_exc()
                if self.callbacks.get("on_error"):
                    self.callbacks["on_error"](err)
                else:
                    logging.exception("Trainer initialization failed")

