import requests
from bs4 import BeautifulSoup

from ddgs import DDGS

from .meta_search.prompts import SYSTEM_PROMPT, build_prompt_meta, summarize_text
from .meta_search.synthesis_essay import SynthesisAgent
import os
from time import perf_counter


OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2"
)

def generate_summary(
    prompt: str,
    system_prompt: str,
    max_tokens: int,
    model: str = OLLAMA_MODEL
) -> str:

    start = perf_counter()

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": model,
            "system": system_prompt,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.1,
                "num_predict": max_tokens,
                "num_ctx": 8192
            }
        },
        timeout=(5, 120)
    )

    response.raise_for_status()

    data = response.json()

    evaluation_duration = (
        data.get("eval_duration", 0) / 1e9
    )

    tokens_generated = data.get("eval_count", 0)

    tokens_per_second = (
        tokens_generated / evaluation_duration
        if evaluation_duration > 0
        else 0
    )

    print({
        "model": model,
        "input_tokens": data.get("prompt_eval_count"),
        "output_tokens": tokens_generated,
        "tokens_per_second": round(tokens_per_second, 2),
        "execution_time": round(perf_counter() - start, 2)
    })

    return data["response"].strip()


def shorten_text(text: str, max_length: int) -> str:
    """Shorten text to a maximum length, preserving whole words.
    Args:
        text (str): The input text to shorten.
        max_length (int): The maximum length of the shortened text.
    Returns:
        str: The shortened text, with an ellipsis if it was truncated."""
    if len(text) <= max_length:
        return text

    shortened = text[:max_length].rsplit(" ", 1)[0]
    return shortened + "..." if shortened else text[:max_length] + "..."


def web_search(query: str, k: int = 10) -> list[dict]:
    results = list(DDGS().text(
        query=query,
        max_results=k,
        backend="google,bing,brave,duckduckgo,yahoo"
    ))

    if len(results) == 0:
        return False

    results = [
         { 
            **result,
            "body": shorten_text(result.get("body", ""), 400)
        }
            for result in results
    ]

    return results
    

def summarize_result(result: dict, token_length: int = 100) -> str:
    """AI summary of one webpage of google search result.
    Args:
        result (dict): A dictionary containing the URL, title, and description of a webpage.
        token_length (int): The maximum number of tokens in the summary.
    Returns:
        str: A text summary of the webpage."""
    text = extract_webpage_text(result["href"])

    if not text:
        return False

    return summarize_text(text, token_length)


def summarize_results(search_term: str, 
                      sub_summaries: list[str],
                      sub_summary_tokens: int = 150,
                      max_summary_tokens: int = 1000,
                      model: str = OLLAMA_MODEL
                    ) -> str:
    """AI summary of one webpage.
    Args:
        search_term (str): The search term used to find the webpage.
        sub_summaries (list[str]): A list of summaries for each webpage.
        sub_summary_tokens (int): The maximum number of tokens in each sub-summary.
        max_summary_tokens (int): The maximum number of tokens in the final summary.
    Returns:
        str: A text summary of the webpage."""

    if not sub_summaries:
            return "Insufficient information."
    
    prompt = build_prompt_meta(
        search_term=search_term,
        sub_summaries=sub_summaries,
        sub_summary_tokens=sub_summary_tokens,
        max_summary_tokens=max_summary_tokens
    )

    return generate_summary(
        prompt=prompt,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=max_summary_tokens,
        model=model
    )


def extract_webpage_text(url: str) -> str:
    """Fetch a webpage and concatenate its HTML inner text."""

    try: 
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30
        )

        if not response.ok:
                return False
        
        soup = BeautifulSoup(response.text, "html.parser")
    
        # Remove non-content elements
        for tag in soup(["script", "style", "noscript", "template"]):
            tag.decompose()
    
        # Concatenate all remaining inner text
        text = " ".join(soup.stripped_strings)
    
        return text
    except requests.RequestException:
        return False