from api.utilities.utilities import extract_webpage_text, summarize_result, summarize_results, web_search
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from time import perf_counter
import logging

from .prompts import summarize_text

from .exceptions import SearchFailure, SynthesisFailure



logger = logging.getLogger(__name__)

MAX_FETCH_WORKERS = 8
MAX_LLM_WORKERS = 2

LLM_SEMAPHORE = BoundedSemaphore(MAX_LLM_WORKERS)


def search_and_summarize(
    search_term: str,
    k: int = 5,
    sub_summary_tokens: int = 150,
    max_summary_tokens: int = 800
) -> dict:

    start = perf_counter()
    print("[START] search_and_summarize", flush=True)

    print(f"[SEARCHING] {search_term}", flush=True)

    try:
        results = web_search(search_term, k)

    except Exception as exc:
        raise SearchFailure(
            "Try again."
        ) from exc

    search_time = perf_counter() - start

    print(f"[SEARCH COMPLETED] {len(results)} results", flush=True)
    print(results, flush=True)

    def process_result(result: dict) -> dict:

        print("[PROCESS_RESULT CALLED]", flush=True)

        url = result.get("href") or result.get("url")

        try:
            if not url:
                raise ValueError("Missing webpage URL.")

            print(f"[FETCHING] {url}")

            text = extract_webpage_text(url)

            if not text or not text.strip():
                raise ValueError("No webpage content found.")

            print(f"[EXTRACTED] {len(text)} characters")

            with LLM_SEMAPHORE:

                print(f"[SUMMARIZING] {url}")

                summary = summarize_text(
                    text,
                    sub_summary_tokens
                )

                if not summary or (
                    summary.strip().lower().rstrip(".")
                    == "insufficient information"
                ):
                    raise ValueError("Insufficient source information.")

                print(f"[COMPLETED] {url}")

                return {
                    **result,
                    "summary": summary,
                    "status": "ok",
                    "error": None
                }

        except Exception as exc:

            logger.exception("Failed to summarize: %s", url)

            return {
                **result,
                "summary": None,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}"
            }

    # Process search results concurrently
    summarization_start = perf_counter()

    with ThreadPoolExecutor(
        max_workers=MAX_FETCH_WORKERS
    ) as executor:

        summarized_results = list(
            executor.map(process_result, results)
        )

    summarization_time = (
        perf_counter() - summarization_start
    )

    # Collect successful summaries
    sub_summaries = [
        result["summary"]
        for result in summarized_results
        if result["status"] == "ok"
    ]

    # Generate the final synthesis
    synthesis_start = perf_counter()

    final_summary = None

    if sub_summaries:
        try:
            with LLM_SEMAPHORE:

                final_summary = summarize_results(
                    search_term=search_term,
                    sub_summaries=sub_summaries,
                    sub_summary_tokens=sub_summary_tokens,
                    max_summary_tokens=max_summary_tokens
                )

        except Exception as exc:
            raise SynthesisFailure(
                sources=summarized_results
            ) from exc

    synthesis_time = perf_counter() - synthesis_start

    return {
        "search_term": search_term,
        "result_count": len(results),
        "summarized_count": len(sub_summaries),
        "summarized_results": summarized_results,
        "summary": final_summary,
        "execution_time": {
            "search": round(search_time, 2),
            "summarization": round(summarization_time, 2),
            "synthesis": round(synthesis_time, 2),
            "total": round(perf_counter() - start, 2)
        }
    }