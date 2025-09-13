import os
from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI
from google import genai
from enum import Enum, auto
from google.genai import types
from ollama import chat, Client
from ollama import ChatResponse


load_dotenv()

ollama_client = Client(host="http://localhost:11434")

deepseek_api_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com"
)

groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
)

google_genai_api_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
)

openrouter_api_client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

vllm_client = OpenAI(
    api_key="key",
    base_url="http://localhost:8000/v1",
)


class ModelProvider(Enum):
    """Model providers/platforms"""

    GOOGLE = auto()
    OLLAMA = auto()
    DEEPSEEK = auto()
    GROQ = auto()
    OPENROUTER = auto()
    VLLM = auto()


class Models(Enum):
    """All supported models across providers"""

    # DeepSeek models
    DEEPSEEK_V3_671B = ("deepseek-chat", ModelProvider.DEEPSEEK)
    DEEPSEEK_R1_671B = ("deepseek-reasoner", ModelProvider.DEEPSEEK)

    # Ollama models
    GEMMA3_27B = ("gemma3:27b-it-q4_K_M", ModelProvider.OLLAMA)
    GEMMA3_12B = ("gemma3:12b-it-q4_K_M", ModelProvider.OLLAMA)
    GEMMA3_1B = ("gemma3:1b", ModelProvider.OLLAMA)
    DEEPSEEK_R1_DQWEN_32B = (
        "deepseek-r1:32b-qwen-distill-q4_K_M",
        ModelProvider.OLLAMA,
    )

    DEEPSEEK_R1_DQWEN_14B = (
        "deepseek-r1:14b-qwen-distill-q8_0",
        ModelProvider.OLLAMA,
    )

    # Groq models
    DEEPSEEK_R1_DLLAMA_70B = (
        "deepseek-r1-distill-llama-70b", ModelProvider.GROQ)
    GROQ_DS_R1_DQWEN_32B = ("deepseek-r1-distill-qwen-32b", ModelProvider.GROQ)
    GROQ_QWEN_QWQ_32B = ("qwen-qwq-32b", ModelProvider.GROQ)

    # OpenRouter models
    OPENR_QWEN_QWQ_32B = ("qwen/qwq-32b:free", ModelProvider.OPENROUTER)

    VLLM_CURRENT = ("vllm/current", ModelProvider.VLLM)
    VLLM_DEEPSEEK_R1_DQWEN_32B = (
        "RedHatAI/DeepSeek-R1-Distill-Qwen-32B-FP8-dynamic", ModelProvider.VLLM)
    VLLM_DEEPSEEK_R1_DLLAMA_14B = (
        "deepseek-r1:14b-llama-distill-fp8-dynamic", ModelProvider.VLLM)
    VLLM_GEMMA3_27B = (
        "google/gemma-3-27b-it", ModelProvider.VLLM)

    def __init__(self, model_name, provider):
        self.model_name = model_name
        self.provider = provider

    @property
    def value(self):
        """For backwards compatibility"""
        return self.model_name


def _get_client_for_model(model: Models):
    # Check the provider attribute instead of nested enum classes
    if model.provider == ModelProvider.DEEPSEEK:
        return deepseek_api_client
    elif model.provider == ModelProvider.GOOGLE:
        raise ValueError("Google models not implemented yet")
        # return google_genai_api_client
    elif model.provider == ModelProvider.OLLAMA:
        return ollama_client
    elif model.provider == ModelProvider.GROQ:
        return groq_client
    elif model.provider == ModelProvider.OPENROUTER:
        return openrouter_api_client
    elif model.provider == ModelProvider.VLLM:
        return vllm_client
    else:
        raise ValueError(f"Invalid model provider: {model.provider}")


def make_request_to_model(
    model: Models,
    user_prompt,
    system_prompt,
    max_tokens=None,
    temperature=0.0,
    return_reasoning=False,
    top_p=None,
    min_p=None,
    top_k=None,
):
    client = _get_client_for_model(model)

    response = None

    try:
        # check client type
        if client.__class__ == OpenAI and model.provider == ModelProvider.VLLM:
            response = client.chat.completions.create(
                model=model.value,
                max_tokens=max_tokens,  # Ensure reasonable max_tokens
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                stream=False,
                temperature=temperature,

            )

            print("Response type:", type(response))
            print("Response structure:", response)

            # Handle different possible response structures
            if hasattr(response, 'choices') and len(response.choices) > 0:
                choice = response.choices[0]
                if hasattr(choice, 'message'):
                    content = choice.message.content
                    # Handle empty content
                    if not content:
                        print(
                            f"Warning: Empty content received. Finish reason: {choice.finish_reason}")
                        if choice.finish_reason == 'length':
                            print(
                                "Model hit max token limit - try increasing max_tokens or reducing prompt size")
                        content = "Unknown"  # Default fallback label
                elif hasattr(choice, 'text'):
                    content = choice.text
                    if not content:
                        content = "Unknown"  # Default fallback label
                else:
                    print(f"Unexpected response structure: {choice}")
                    return "Unknown"  # Return string fallback
            else:
                print(f"No choices in response: {response}")
                return "Unknown"  # Return string fallback

        # OpenAI Client
        if client.__class__ == OpenAI and model.provider == ModelProvider.DEEPSEEK:
            response = client.chat.completions.create(
                model=model.value,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                stream=False,
                temperature=temperature,
            )

            if return_reasoning:
                return (
                    response.choices[0].message.content,
                    response.choices[0].message.reasoning_content,
                )

            return response.choices[0].message.content

        if client.__class__ == OpenAI and model.provider == ModelProvider.OPENROUTER:
            response = client.chat.completions.create(
                model=model.value,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                stream=False,
                temperature=temperature,
            )

            content = response.choices[0].message.content
            if return_reasoning:

                # get reasoning reasoning between <think> tags in content

                reasoning = content.split("<think>")[1].split("</think>")[0]
                content = content.split("<think>")[
                    0] + content.split("</think>")[1]

                return content, reasoning

            return content

        # Ollama Client
        elif client.__class__ == Client:
            response: ChatResponse = ollama_client.chat(
                model=model.value,
                messages=[
                    {"role": "user", "content": system_prompt + user_prompt},
                ],
                stream=False,
                options={"temperature": temperature, "max_tokens": max_tokens},
            )

            content = response.message.content
            if return_reasoning:
                # get reasoning reasoning between <think> tags in content

                reasoning = content.split("<think>")[1].split("</think>")[0]
                content = content.split("<think>")[
                    0] + content.split("</think>")[1]

                return content, reasoning
            return content

        # Google Genai Client
        elif client.__class__ == genai.Client:
            response = client.models.generate_content(
                model=model.value,
                config=types.GenerateContentConfig(
                    # system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
                contents=[system_prompt + user_prompt],
            )

            return response.candidates[0].content.parts[0].text

        # Groq Client
        elif client.__class__ == Groq:
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=model.value,
                temperature=temperature,
                max_completion_tokens=max_tokens,
                stream=False,
                top_p=top_p,
                # min_p=min_p,
                # top_k=top_k,
            )

            if return_reasoning:
                reasoning = (
                    response.choices[0]
                    .message.content.split("<think>")[1]
                    .split("</think>")[0]
                )
                content = (
                    response.choices[0].message.content.split("<think>")[0]
                    + response.choices[0].message.content.split("</think>")[1]
                )

                return content, reasoning
            return response.choices[0].message.content

    except Exception as e:
        print(f"Error: {e}")
        return None
