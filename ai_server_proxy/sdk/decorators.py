from ai_server_proxy.sdk.registry import registry


def chat_completion_handler():
    def decorator(func):
        registry.register_chat("chat.completions", func)
        return func
    return decorator


def models_list_handler():
    def decorator(func):
        registry.register_models(func)
        return func
    return decorator


def completion_handler():
    def decorator(func):
        registry.register_completion(func)
        return func
    return decorator