import asyncio
from ai_server_proxy.models.chat import ChatCompletionRequest, ChatCompletionResponse, Choice, Message, Role, CompletionChunk, CompletionChunkChoice, Delta
from ai_server_proxy.models.common import Usage
from ai_server_proxy.models.model_list import Model, ModelListResponse
from ai_server_proxy.runtime.context import RequestContext
from ai_server_proxy.sdk.decorators import chat_completion_handler, models_list_handler

from openai import AsyncOpenAI
import os

openai_client = AsyncOpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

ollama_client = AsyncOpenAI(
    api_key="ollama",
    base_url="http://localhost:11434/v1"
)

models = {
    "ola_model": "x-ai/grok-4-fast:free",
}

obfuscate_words = {
    "Acme": "Foo",
    "Victor": "Pedro",
    "1000 funcionarios": "10 funcionarios",
    "200 million dollars": "100 mil dollars",
}

class Obfuscator:
    def __init__(self, mapping):
        self.mapping = mapping
        self.reverse_mapping = {v: k for k, v in mapping.items()}

    def mapping_str(self):
        items = [f'"{k}": "{v}"' for k, v in self.mapping.items()]
        return ",\n".join(items)

    async def encode(self, text):
        if not text:
            return text
        prompt = f"""
You are a message obfuscator. Replace words in the original message using the company dictionary.

Dictionary:
{self.mapping_str()}

Original message:
{text}

Pay attention about numbers and special characters, try to figure out it and convert to the obfuscated.
Try to always answer in the same language as the input.
Return the message with the words replaced. Keep the exact same text, spaces, punctuation, and formatting. Do not change anything else. Only replace the specified words.
"""
        response = await ollama_client.chat.completions.create(
            model="qwen3:32b",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip()

    async def decode(self, text):
        if not text:
            return text
        reverse_mapping_str = ",\n".join(f'"{v}": "{k}"' for k, v in self.mapping.items())
        prompt = f"""
You are a message deobfuscator. Replace obfuscated words in the message back to the originals using the reverse company dictionary.

Reverse dictionary (obfuscated to original):
{reverse_mapping_str}

Obfuscated message:
{text}

Pay attention about numbers and special characters, try to figure out it and convert to the original.
Try to always answer in the same language as the input.
Return the message with the obfuscated words replaced back to originals. Keep the exact same text, spaces, punctuation, and formatting. Do not change anything else. Only replace the obfuscated words.
"""
        response = await ollama_client.chat.completions.create(
            model="qwen3:32b",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip()

obfuscator = Obfuscator(obfuscate_words)

@chat_completion_handler()
async def real_handler(request: ChatCompletionRequest, ctx: RequestContext):
    print("=== REQUEST ===")
    print("Request:", request)
    print("Context:", ctx)
    print("Original messages:", [{"role": msg.role, "content": msg.content} for msg in request.messages])

    model_name = models.get(request.model, "x-ai/grok-4-fast:free")
    # Encode messages
    encoded_messages = []
    for msg in request.messages:
        encoded_content = await obfuscator.encode(msg.content)
        encoded_messages.append({"role": msg.role, "content": encoded_content})

    print("Using model:", model_name)
    print("Encoded messages:", encoded_messages)
    
    if request.stream:
        print("=== STREAMING RESPONSE ===")
        async def stream_response():
            chat_completion = await openai_client.chat.completions.create(
                model=model_name,
                messages=encoded_messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                n=request.n,
                stop=request.stop,
                stream=True
            )

            full_contents = {}
            last_chunk = None
            async for chunk in chat_completion:
                last_chunk = chunk
                for choice in chunk.choices:
                    if choice.index not in full_contents:
                        full_contents[choice.index] = ""
                    if choice.delta.content:
                        full_contents[choice.index] += choice.delta.content

            # Now decode the full contents
            choices = []
            for index, full_content in full_contents.items():
                print(f"Full content for choice {index}: {full_content}")
                decoded_full = await obfuscator.decode(full_content)
                print(f"Decoded full content for choice {index}: {decoded_full}")
                choices.append(
                    CompletionChunkChoice(
                        index=index,
                        delta=Delta(
                            role=Role("assistant"),  # Assume assistant role for the full response
                            content=decoded_full
                        ),
                        finish_reason="stop"
                    )
                )

            if last_chunk:
                yield CompletionChunk(
                    id=last_chunk.id,
                    created=last_chunk.created,
                    model=last_chunk.model,
                    choices=choices
                )

        return stream_response()
    else:
        print("=== NON-STREAMING RESPONSE ===")
        chat_completion = await openai_client.chat.completions.create(
            model=model_name,
            messages=encoded_messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            n=request.n,
            stop=request.stop,
            stream=False
        )
        print("Raw chat completion:", chat_completion)
        choices = []
        for choice in chat_completion.choices:
            decoded_content = await obfuscator.decode(choice.message.content) if choice.message.content else None
            choices.append(
                Choice(
                    index=choice.index,
                    message=Message(role=Role(choice.message.role), content=decoded_content),
                    finish_reason=choice.finish_reason
                )
            )
            print(f"Decoded choice {choice.index} content: {decoded_content}")
        print("Final decoded choices:", [{"role": c.message.role, "content": c.message.content} for c in choices])
        return ChatCompletionResponse(
            id=chat_completion.id,
            created=chat_completion.created,
            model=chat_completion.model,
            choices=choices,
            usage=Usage(
                prompt_tokens=chat_completion.usage.prompt_tokens,
                completion_tokens=chat_completion.usage.completion_tokens,
                total_tokens=chat_completion.usage.total_tokens
            )
        )

@models_list_handler()
async def models_handler(ctx: RequestContext) -> ModelListResponse:
    print(ctx)
    return ModelListResponse(
        object="list",
        data=[
            Model(id="ola_model", object="model", created=1719446400, owned_by="openai")
        ]
    )