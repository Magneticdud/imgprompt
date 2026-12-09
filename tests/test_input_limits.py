"""Per-provider input-image limits for combined mode.

OpenAI direct exposes no capability endpoint, so its bound mirrors the
equivalent models' OpenRouter descriptors (surveyed 2026-10-04).
"""

from imgprompt.providers.openai_provider import OpenAIProvider


def test_openai_matches_the_openrouter_gpt_image_limit():
    provider = OpenAIProvider()
    for model in OpenAIProvider.supported_models():
        assert provider.max_input_images(model) == 16
