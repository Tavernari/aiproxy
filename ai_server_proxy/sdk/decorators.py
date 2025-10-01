from ai_server_proxy.sdk.registry import registry


def chat_completion_handler():
    def decorator(func):
        registry.register("chat.completions", func)
        return func
    return decorator