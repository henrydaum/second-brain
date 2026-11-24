"""The providers that speak OpenAI's chat-completions format, kept by hand.

Each preset: label (what a person reads), base_url (where the API lives),
key_setting (the secret setting holding its API key, or None when the server
needs none) and models_path (where the model listing is, under base_url).

CONTEXT is a fallback: the context window of well-known models, for listings
that do not say. A live listing always wins.
"""

PRESETS = {
    "openai": {"label": "OpenAI", "base_url": "https://api.openai.com/v1",
               "key_setting": "secret_openai_key", "models_path": "/models"},
    "deepseek": {"label": "DeepSeek", "base_url": "https://api.deepseek.com/v1",
                 "key_setting": "secret_deepseek_key", "models_path": "/models"},
    "groq": {"label": "Groq", "base_url": "https://api.groq.com/openai/v1",
             "key_setting": "secret_groq_key", "models_path": "/models"},
    "openrouter": {"label": "OpenRouter", "base_url": "https://openrouter.ai/api/v1",
                   "key_setting": "secret_openrouter_key", "models_path": "/models"},
    "mistral": {"label": "Mistral", "base_url": "https://api.mistral.ai/v1",
                "key_setting": "secret_mistral_key", "models_path": "/models"},
    "xai": {"label": "xAI", "base_url": "https://api.x.ai/v1",
            "key_setting": "secret_xai_key", "models_path": "/models"},
    "together": {"label": "Together AI", "base_url": "https://api.together.xyz/v1",
                 "key_setting": "secret_together_key", "models_path": "/models"},
    "gemini": {"label": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "key_setting": "secret_gemini_key", "models_path": "/models"},
    "ollama": {"label": "Ollama (this computer)", "base_url": "http://localhost:11434/v1",
               "key_setting": None, "models_path": "/models"},
    "lmstudio": {"label": "LM Studio (this computer)", "base_url": "http://localhost:1234/v1",
                 "key_setting": None, "models_path": "/models"},
    "custom": {"label": "Custom server", "base_url": "",
               "key_setting": "secret_custom_key", "models_path": "/models"},
}

CONTEXT = {
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-4.1": 1047576,
    "gpt-4.1-mini": 1047576,
    "o3": 200000,
    "o4-mini": 200000,
    "deepseek-chat": 64000,
    "deepseek-reasoner": 64000,
    "mistral-large-latest": 128000,
    "grok-3": 131072,
    "gemini-2.0-flash": 1048576,
    "gemini-2.5-pro": 1048576,
    "llama-3.3-70b-versatile": 131072,
}
