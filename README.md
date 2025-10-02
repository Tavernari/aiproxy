# AIProxy

AIProxy is a unified proxy server for AI chat completion APIs, providing a consistent interface across multiple providers such as OpenAI, Gemini, Grok, and others. It supports both streaming and non-streaming responses, with a focus on extensibility and observability.

## Development Notes

This project is being developed live on YouTube, showcasing vibe coding techniques and tools. The implementation was done exclusively using Grok code fast, demonstrating efficient AI-assisted development workflows.

### Models Used

- **Grok**: Primary model for code generation and problem-solving

## Features

- **Unified API**: Single HTTP interface for chat completions across providers
- **Streaming Support**: Server-Sent Events (SSE) for real-time streaming responses
- **Provider Agnostic**: Pluggable handlers for different AI providers
- **Authentication**: Secure proxy token authentication
- **Observability**: Request IDs, structured logging, and metrics hooks
- **Extensible**: Easy to add new providers via handler interfaces

## Installation

### Prerequisites

- Python 3.11+
- pip

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Starting the Server

```python
import ai_server_proxy

ai_server_proxy.listen(host="0.0.0.0", port=8000)
```

Or from command line:

```bash
python -m ai_server_proxy
```

### Environment Variables

- `PROXY_API_KEY`: Required API key for client authentication
- `MAX_MAX_TOKENS`: Optional limit for maximum tokens per request

## API

### Chat Completions

#### Non-Streaming

```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Authorization: Bearer your_proxy_key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-3.5-turbo",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

#### Streaming

```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Authorization: Bearer your_proxy_key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-3.5-turbo",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

### Provider Routing

You can specify the provider via header:

```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Authorization: Bearer your_proxy_key" \
  -H "X-Provider: openai" \
  -H "Content-Type: application/json" \
  -d '{...}'
```

Or via path (if supported):

```bash
curl -X POST "http://localhost:8000/v1/openai/chat/completions" \
  -H "Authorization: Bearer your_proxy_key" \
  -H "Content-Type: application/json" \
  -d '{...}'
```

### Models List

```bash
curl -X GET "http://localhost:8000/v1/models" \
  -H "Authorization: Bearer your_proxy_key"
```

## Development

### Running Tests

```bash
pytest
```

### Adding New Providers

Implement a handler using the decorator:

```python
from ai_server_proxy.sdk.decorators import chat_completion_handler
from ai_server_proxy.models.chat import ChatCompletionRequest, ChatCompletionResponse
from ai_server_proxy.runtime.context import RequestContext

@chat_completion_handler(provider="your_provider")
async def your_handler(request: ChatCompletionRequest, ctx: RequestContext) -> ChatCompletionResponse:
    # Your implementation here
    pass
```

## Project Structure

```
ai_server_proxy/
├── app.py                 # HTTP routes and FastAPI app
├── models/                # Pydantic models for requests/responses
│   ├── chat.py
│   ├── common.py
│   ├── completions.py
│   └── model_list.py
├── runtime/
│   └── context.py         # Request context
├── sdk/
│   ├── decorators.py      # Handler registration decorators
│   └── registry.py        # Handler registry
├── settings.py            # Configuration
├── test.py                # Test handlers
└── __main__.py            # Server entrypoint
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License.