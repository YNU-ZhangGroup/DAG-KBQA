# Level: api, webui > chat > tuner > dsets > extras, hparams

from llmtuner.chat import ChatModel
from llmtuner.tuner import export_model, run_exp


def __getattr__(name):
    if name == "create_app":
        from llmtuner.api import create_app
        return create_app
    if name in ("create_ui", "create_web_demo"):
        from llmtuner.webui import create_ui, create_web_demo
        return {"create_ui": create_ui, "create_web_demo": create_web_demo}[name]
    raise AttributeError(name)


__version__ = "0.1.8"
