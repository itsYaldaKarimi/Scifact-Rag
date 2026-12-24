
import sys
import json
import requests

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Make the retrieval module accessible.
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from retrieval.search import (
    load_retrieval_components,
    retrieve_documents
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2:3b"

TOP_K = 5
TEMPERATURE = 0.1
REQUEST_TIMEOUT = 180


# --------------------------------------------------
# OLLAMA COMMUNICATION
# --------------------------------------------------

def generate_response(prompt, json_mode=False):
    """
    Generate a response using the local Ollama model.

    JSON mode is used for evidence screening.
    """

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.0 if json_mode else TEMPERATURE
        }
    }

    if json_mode:
        payload["format"] = "json"

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    return data["message"]["content"]


# --------------------------------------------------
# EVIDENCE RELEVANCE SCREENING
# --------------------------------------------------

def build_screening_prompt(question, results):
    """
    Ask the model to identify evidence that directly
    addresses the question.
    """

    source_parts = []

    for result in results:

        source_parts.append(
            f"[Source {result['rank']}]\n"
            f"Title: {result['title']}\n"
            f"Document ID: {result['doc_id']}\n"
            f"Evidence: {result['text']}\n"
        )

    sources_text = "\n".join(source_parts)

    return f"""
You are an evidence relevance evaluator.

Your task is to determine whether the supplied scientific
passages directly provide evidence for answering a question.

Use ONLY the supplied passages.

IMPORTANT RULES:

1. A source is directly relevant only when its text
   addresses the scientific subject AND the outcome
   or relationship asked about.

2. A paper mentioning the general topic is not enough.

3. A paper about vitamin D and general health, for example,
   is not direct evidence about respiratory infections
   unless respiratory infections are actually discussed.

4. A paper about lung function and lung cancer is not
   automatically evidence about whether smoking increases
   lung cancer risk.

5. Do not use your general scientific knowledge.

6. Do not infer findings that are not stated in the text.

7. Do not invent quotations.

8. A source may be relevant even if it reports an association,
   an absence of an effect, or contradictory findings.
   The passage must actually report the relevant relationship.

9. If a source is only indirectly related, classify it
   as not directly relevant.

For every source, return:

- source: its integer source number
- directly_relevant: true or false
- supporting_quote: an exact continuous quotation copied
  from that source's Evidence text, or an empty string
- reason: a short explanation

A quotation is required for every source marked true.

If no passage directly addresses the question,
mark every source false.

Return valid JSON only, using this structure:

{{
    "assessments": [
        {{
            "source": 1,
            "directly_relevant": true,
            "supporting_quote": "Exact text copied from the passage.",
            "reason": "The passage directly reports the requested relationship."
        }}
    ]
}}

USER QUESTION:

{question}

SCIENTIFIC SOURCES:

{sources_text}
""".strip()


def normalize_for_matching(text):
    """
    Normalize whitespace and capitalization for
    exact quotation verification.
    """

    return " ".join(text.lower().split())


def screen_relevant_sources(question, results):
    """
    Select sources that the model identifies as directly
    relevant and whose supporting quotations can be
    verified against the actual retrieved passage.

    If verification fails, the source is rejected.
    """

    if not results:
        return []

    prompt = build_screening_prompt(
        question,
        results
    )

    print("Checking evidence relevance...")

    raw_response = generate_response(
        prompt,
        json_mode=True
    )

    try:
        screening_data = json.loads(raw_response)
    except json.JSONDecodeError as error:
        raise ValueError(
            "The evidence screening model returned invalid JSON."
        ) from error

    assessments = screening_data.get("assessments", [])

    if not isinstance(assessments, list):
        raise ValueError(
            "Invalid evidence screening format."
        )

    # Map source rank to its original retrieved passage.
    result_by_rank = {
        result["rank"]: result
        for result in results
    }

    accepted = []
    verified_ranks = set()

    for assessment in assessments:

        try:
            source_rank = int(assessment["source"])
        except (KeyError, TypeError, ValueError):
            continue

        if source_rank in verified_ranks:
            continue

        original_result = result_by_rank.get(source_rank)

        if original_result is None:
            continue

        if assessment.get("directly_relevant") is not True:
            continue

        quote = assessment.get("supporting_quote", "")

        if not isinstance(quote, str) or len(quote.strip()) < 20:
            continue

        # Verify that the quotation is actually present
        # in the retrieved scientific passage.
        normalized_quote = normalize_for_matching(quote)
        normalized_evidence = normalize_for_matching(
            original_result["text"]
        )

        if normalized_quote not in normalized_evidence:
            print(
                f"Rejected Source {source_rank}: "
                "supporting quotation could not be verified."
            )
            continue

        accepted.append(original_result)
        verified_ranks.add(source_rank)

    # Restore the original retrieval order and assign
    # new citation numbers for the final answer.
    accepted.sort(key=lambda result: result["rank"])

    for rank, result in enumerate(accepted, start=1):
        result["rank"] = rank

    print(
        f"Directly relevant and quote-verified sources: "
        f"{len(accepted)}"
    )

    return accepted


# --------------------------------------------------
# BUILD SCIENTIFIC EVIDENCE CONTEXT
# --------------------------------------------------

def build_context(results):
    """
    Format only accepted evidence for the final answer.
    """

    context_parts = []

    for result in results:

        source = (
            f"[Source {result['rank']}]\n"
            f"Title: {result['title']}\n"
            f"Document ID: {result['doc_id']}\n"
            f"Chunk ID: {result['chunk_id']}\n"
            f"Evidence: {result['text']}\n"
        )

        context_parts.append(source)

    return "\n".join(context_parts)


# --------------------------------------------------
# FINAL ANSWER GENERATION
# --------------------------------------------------

def build_prompt(question, context):
    """
    Build a strict evidence-grounded answer prompt.
    """

    return f"""
You are a scientific research assistant.

Answer the user's question using ONLY the verified
scientific passages provided in the context.

INSTRUCTIONS:

1. Answer the actual question directly.

2. Every factual scientific claim must be supported
   by at least one supplied source.

3. Cite claims using the exact labels:
   [Source 1], [Source 2], and so on.

4. Never invent statistics, study findings,
   paper conclusions, or citations.

5. Do not introduce scientific knowledge
   from outside the supplied passages.

6. Do not confuse a paper's background,
   objective, or hypothesis with its results.

7. Distinguish association from causation.
   Do not claim causation unless the evidence
   establishes it.

8. Do not use a paper about a related topic
   as evidence for a relationship it did not examine.

9. If the available evidence is insufficient,
   clearly state what cannot be concluded.

10. Do not invent mechanisms, explanations,
    limitations, or recommendations.

11. Do not cite a source unless its actual text
    supports the specific claim.

RESPONSE STRUCTURE:

Direct answer:
Provide a concise answer supported by the evidence.

Evidence:
Explain the relevant findings and cite them.

Limitations:
Mention only limitations that are supported
or clearly indicated by the supplied evidence.

VERIFIED SCIENTIFIC CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
""".strip()


# --------------------------------------------------
# COMPLETE RAG PIPELINE
# --------------------------------------------------

def answer_question(question, model, index, metadata):
    """
    Complete pipeline:

    Question
        -> Retrieval
        -> Evidence relevance screening
        -> Exact quotation verification
        -> Context construction
        -> LLM answer generation
    """

    # Step 1: Retrieve unique scientific documents.
    results = retrieve_documents(
        question,
        model,
        index,
        metadata,
        top_k=TOP_K
    )

    if not results:
        return (
            "No scientific documents were retrieved.",
            []
        )

    # Step 2: Screen the retrieved documents.
    verified_sources = screen_relevant_sources(
        question,
        results
    )

    # Step 3: Abstain if no source passes screening.
    if not verified_sources:
        return (
            "Insufficient evidence: the retrieved passages "
            "do not provide directly relevant, verifiable "
            "scientific evidence to answer this question.",
            []
        )

    # Step 4: Build context from verified sources only.
    context = build_context(verified_sources)

    # Step 5: Generate the final answer.
    prompt = build_prompt(
        question,
        context
    )

    answer = generate_response(prompt)

    return answer, verified_sources


# --------------------------------------------------
# INTERACTIVE APPLICATION
# --------------------------------------------------

def main():

    print("Initializing RAG system...")

    model, index, metadata = load_retrieval_components()

    print("\nRAG SYSTEM READY")
    print("----------------")

    while True:

        question = input(
            "\nEnter your scientific question "
            "(or type 'exit'): "
        ).strip()

        if question.lower() == "exit":
            print("Exiting RAG system.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:

            print(
                "\nRetrieving evidence and generating answer..."
            )

            answer, sources = answer_question(
                question,
                model,
                index,
                metadata
            )

            print("\nGENERATED ANSWER")
            print("----------------")
            print(answer)

            print("\nVERIFIED RETRIEVED SOURCES")
            print("-------------------------")

            if not sources:
                print("No sources passed the evidence screening.")

            for source in sources:

                print(
                    f"\n[Source {source['rank']}] "
                    f"{source['title']}"
                )

                print(f"Document ID: {source['doc_id']}")
                print(f"Chunk ID: {source['chunk_id']}")

                print(
                    f"Similarity: "
                    f"{source['similarity_score']:.4f}"
                )

        except requests.exceptions.ConnectionError:

            print(
                "\nCould not connect to Ollama. "
                "Make sure the Ollama application is running."
            )

        except requests.exceptions.Timeout:

            print(
                "\nOllama took too long to respond. "
                "Try again or use a shorter question."
            )

        except requests.exceptions.RequestException as error:

            print(f"\nOllama API error: {error}")

        except Exception as error:

            print(f"\nRAG error: {error}")


if __name__ == "__main__":
    main()
