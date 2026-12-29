"""Settings/key storage and the background worker thread."""
import os

from PySide6.QtCore import QSettings, QThread, Signal

import services

_SERVICE = "rag-mcq-studio"


class Store:
    """
    Non-secret preferences go to QSettings. API keys go to the OS keychain via the
    optional `keyring` package. Without it (or without a working backend) keys are
    kept in memory for the current session only and are NEVER written to disk.
    """

    def __init__(self):
        self.q = QSettings("RagMcqStudio", "RagMcqStudio")
        self._mem = {}
        try:
            import keyring
            self._kr = keyring
        except Exception:
            self._kr = None

    # preferences
    def get(self, key, default=None):
        return self.q.value(key, default)

    def set(self, key, value):
        self.q.setValue(key, value)

    # keys
    @property
    def secure_available(self):
        return self._kr is not None

    def set_api_key(self, provider, key):
        """Returns where the key ended up: 'keychain' or 'session'."""
        if self._kr is not None:
            try:
                self._kr.set_password(_SERVICE, provider, key)
                self._mem.pop(provider, None)
                return "keychain"
            except Exception:
                pass
        self._mem[provider] = key
        return "session"

    def get_api_key(self, provider):
        if provider in self._mem:
            return self._mem[provider]
        if self._kr is not None:
            try:
                k = self._kr.get_password(_SERVICE, provider)
                if k:
                    return k
            except Exception:
                pass
        env = services.PROVIDERS.get(provider, {}).get("env")
        return os.environ.get(env, "") if env else ""

    def has_api_key(self, provider):
        return bool(self.get_api_key(provider))

    def delete_api_key(self, provider):
        self._mem.pop(provider, None)
        if self._kr is not None:
            try:
                self._kr.delete_password(_SERVICE, provider)
            except Exception:
                pass

    def llm_config(self):
        # provider = self.get("provider", "Anthropic")
        provider = self.get("provider", "Groq")
        if provider not in services.PROVIDERS:
            # provider = "Anthropic"
            provider = "Groq"
        models = services.PROVIDERS[provider]["models"]
        model = self.get("model/" + provider, models[0] if models else "")
        return services.LLMConfig(
            provider=provider,
            model=model,
            base_url=self.get("base_url/" + provider, ""),
            api_key=self.get_api_key(provider),
        )


class Worker(QThread):
    """Runs fn(*args, progress=cb) off the UI thread."""
    progress = Signal(int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, parent=None):
        super().__init__(parent)
        self.fn, self.args = fn, args
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def _cb(self, pct, msg):
        if self._cancel:
            raise InterruptedError()
        self.progress.emit(int(pct), msg)

    def run(self):
        try:
            res = self.fn(*self.args, progress=self._cb)
        except InterruptedError:
            self.failed.emit("Cancelled")
        except Exception as e:  # surfaced to the user in a dialog
            self.failed.emit(f"{type(e).__name__}: {e}")
        else:
            self.done.emit(res)


# Keep detached running QThreads alive until they finish.
_RETAINED_WORKERS = set()


def _disconnect_worker(worker):
    for sig in (worker.progress, worker.done, worker.failed):
        try:
            sig.disconnect()
        except (RuntimeError, TypeError):
            pass


def retain_worker(worker):
    """Disconnect UI callbacks and keep a running QThread alive until finished."""
    _disconnect_worker(worker)
    try:
        worker.setParent(None)
    except RuntimeError:
        pass
    _RETAINED_WORKERS.add(worker)
    worker.finished.connect(lambda w=worker: _RETAINED_WORKERS.discard(w))
    if not worker.isRunning():
        _RETAINED_WORKERS.discard(worker)


def running_retained_workers():
    return [w for w in list(_RETAINED_WORKERS) if w.isRunning()]
