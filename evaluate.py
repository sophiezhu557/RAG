import json
import os
import re
import time
from pathlib import Path
from decimal import Decimal

import pandas as pd

from ragas import EvaluationDataset, evaluate
from ragas.metrics import (
    FactualCorrectness,
    Faithfulness,
    LLMContextRecall,
    LLMContextPrecisionWithReference,
)
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI

from main import available_sha1s, run_rag


# ==================================================
# 1. Configuration
# ==================================================

EVAL_DIR = Path(__file__).resolve().parent / "evaluation"

DATASET = "challenge"  # "basic" or "challenge"
TEST_LIMIT = None      # Set to 5 for initial testing

BASIC_QUESTION_FILE = EVAL_DIR / "test_questions.json"
CHALLENGE_QUESTION_FILE = EVAL_DIR / "questions.json"
ANSWER_FILE = EVAL_DIR / "answers_groud_truth.json"
DATASET = "challenge"
TEST_LIMIT = None

RETRIEVAL_METHOD = "hybrid"
USE_QUERY_REWRITE = False


results_dir = EVAL_DIR / "results"
results_dir.mkdir(exist_ok=True)
experiment_name = (
    f"{DATASET}_{RETRIEVAL_METHOD}"
    f"_rewrite_{USE_QUERY_REWRITE}")
results_path = (results_dir /f"ragas_results_{experiment_name}.csv")
retrieved_chunks_path = (results_dir /f"retrieved_chunks_{experiment_name}.csv")


# ==================================================
# 2. Load and standardize evaluation dataset
# ==================================================

def load_questions():

    if DATASET == "basic":

        questions = json.loads(
            BASIC_QUESTION_FILE.read_text(encoding="utf-8")
        )

        for item in questions:

            sha1 = Path(item["pdf"]).stem

            item["kind"] = None
            item["expected_sha1s"] = [sha1]

            item["references"] = [
                {
                    "pdf_sha1": sha1,
                    "page_index": item["page"] - 1,
                }
            ] if item.get("page") is not None else []

        return questions

    # Challenge dataset

    questions = json.loads(
        CHALLENGE_QUESTION_FILE.read_text(encoding="utf-8")
    )

    answers = json.loads(
        ANSWER_FILE.read_text(encoding="utf-8")
    )["answers"]

    answer_mapping = {
        item["question_text"]: item
        for item in answers
    }

    merged_questions = []

    for item in questions:

        answer = answer_mapping[item["text"]]

        expected_sha1s = sorted({
            ref["pdf_sha1"]
            for ref in answer["references"]
        })

        merged_questions.append({
            "question": item["text"],
            "kind": item["kind"],
            "reference": answer["value"],
            "references": answer["references"],
            "expected_sha1s": expected_sha1s,
            "reference_source": "Ilya submission",
            "reasoning_process": answer["reasoning_process"],
        })

    return merged_questions


# ==================================================
# 3. Helper functions
# ==================================================

def add_tokens(first, second):

    if first is None or second is None:
        return None

    return first + second


def reference_to_text(reference):

    if isinstance(reference, list):
        return "; ".join(str(x) for x in reference)

    return str(reference)


def normalize_answer(value):

    return " ".join(
        str(value).strip().casefold().split()
    )


# ==================================================
# 4. Answer Match
# ==================================================

def match_answer(response, reference, kind):

    # Basic dataset does not have structured answer types
    if kind is None:
        return None

    if response is None:
        return False

    raw_response = str(response).strip()
    normalized = normalize_answer(raw_response)

    missing_answers = {
        "n/a",
        "none",
        "not found",
        "not available",
        "answer not found",
    }

    # N/A
    if reference == "N/A":
        return normalized in missing_answers

    # Missing response for an answerable question
    if normalized in missing_answers:
        return False

    # Boolean
    if kind == "boolean":

        boolean_mapping = {
            "true": True,
            "false": False,
            "yes": True,
            "no": False,
        }

        if normalized not in boolean_mapping:
            return None

        return boolean_mapping[normalized] == reference

    # Number
    if kind == "number":

        number = normalized.replace(",", "")

        if re.fullmatch(r"[+-]?\d+(\.\d+)?", number):
            return Decimal(number) == Decimal(str(reference))

        # Currency / units / percentage:
        # leave for RAGAS and manual verification
        return None

    # Single name
    if kind == "name":
        return normalized == normalize_answer(reference)

    # Multiple names
    if kind == "names":

        try:
            values = json.loads(raw_response)
        except json.JSONDecodeError:
            values = None

        if not isinstance(values, list):
            values = re.split(r"[;\n]+", raw_response)

        predicted = {
            normalize_answer(x)
            for x in values
            if str(x).strip()
        }

        expected = {
            normalize_answer(x)
            for x in reference
        }

        return predicted == expected

    return None


# ==================================================
# Page-level evaluation
# ==================================================
def evaluate_pages(references, selected_chunks):
    expected_pages = {
        (ref["pdf_sha1"], ref["page_index"])
        for ref in references
    }

    retrieved_pages = {
        (chunk.sha1, chunk.page - 1)
        for chunks in selected_chunks.values()
        for chunk in chunks
        if chunk.page is not None
    }

    matched_pages = expected_pages & retrieved_pages

    page_hit = (
        int(bool(matched_pages))
        if expected_pages else None
    )

    page_recall = (
        len(matched_pages) / len(expected_pages)
        if expected_pages else None
    )

    return {
        "expected_pages": sorted(expected_pages),
        "retrieved_pages": sorted(retrieved_pages),
        "matched_pages": sorted(matched_pages),
        "page_hit": page_hit,
        "page_recall": page_recall,
    }


# ==================================================
# 6. Main evaluation
# ==================================================

if __name__ == "__main__":

    questions = load_questions()

    if TEST_LIMIT is not None:
        questions = questions[:TEST_LIMIT]

    runs = []
    chunk_rows = []
    samples = []
    scored_ids = []

    for question_id, item in enumerate(questions, start=1):

        question = item["question"]
        reference = item["reference"]
        kind = item["kind"]

        expected_sha1s = set(item["expected_sha1s"])

        row = {
            "question_id": question_id,
            "user_input": question,
            "kind": kind,
            "reference": reference_to_text(reference),
            "reference_source": item.get("reference_source"),
            "reference_reasoning": item.get("reasoning_process"),

            "expected_sha1s": sorted(expected_sha1s),
            "status": "MissingIndex",
            "message": None,
            "route_matches_expected": None,
            "all_routed_indexed": None,
            "reference_coverage_verified": None,
            "matched_companies": None,
            "indexed_companies": None,
            "response": None,
            "evaluation_response": None,

            # Answer evaluation
            "answer_match": None,
            "needs_review": None,

            # Page evaluation
            "expected_pages": sorted({
                (ref["pdf_sha1"], ref["page_index"])
                for ref in item["references"]
            }),
            "retrieved_pages": None,
            "matched_pages": None,
            "page_hit": None,
            "page_recall": None,

            # Token and latency evaluation
            "rewritten_query": None,
            "rewrite_total_tokens": 0,
            "generation_total_tokens": 0,
            "rag_input_tokens": 0,
            "rag_output_tokens": 0,
            "rag_total_tokens": 0,
            "inference_latency": None,
        }

        runs.append(row)

        # ------------------------------------------
        # 6.1 Check knowledge base coverage
        # ------------------------------------------

        missing_sha1s = expected_sha1s - available_sha1s

        if missing_sha1s:

            row["message"] = (
                f"Expected reports not indexed: {missing_sha1s}"
            )

            row["reference_coverage_verified"] = False

            print(
                f"[{question_id}/{len(questions)}] "
                f"{row['message']}",
                flush=True,
            )

            continue

        # ------------------------------------------
        # 6.2 Run RAG
        # ------------------------------------------

        start_time = time.perf_counter()

        completion = run_rag(question,
                             retrieval_method=RETRIEVAL_METHOD,
                             use_query_rewrite=USE_QUERY_REWRITE)

        inference_latency = time.perf_counter() - start_time

        rewrite_usage = completion.rewrite_usage
        generation_usage = completion.generation_usage

        matched_sha1s = {
            entry["sha1"]
            for entry in completion.company_query_list
        }

        indexed_sha1s = {
            entry["sha1"]
            for entry in completion.indexed_companies
        }

        all_routed_indexed = (
            bool(matched_sha1s)
            and matched_sha1s == indexed_sha1s
        )

        if DATASET == "basic":
            route_matches_expected = (
                matched_sha1s == expected_sha1s
            )

        else:
            # Reference reports may not cover every
            # company mentioned in the question
            route_matches_expected = (
                expected_sha1s.issubset(matched_sha1s)
                if expected_sha1s else None
            )

        reference_coverage_verified = (
            expected_sha1s.issubset(indexed_sha1s)
            if expected_sha1s else None
        )

        # ------------------------------------------
        # 6.3 Record RAG response
        # ------------------------------------------

        row.update(
            status=completion.status,
            message=completion.message,

            route_matches_expected=route_matches_expected,
            all_routed_indexed=all_routed_indexed,
            reference_coverage_verified=(
                reference_coverage_verified
            ),

            matched_companies="; ".join(
                entry["company_name"]
                for entry in completion.company_query_list
            ),

            indexed_companies="; ".join(
                entry["company_name"]
                for entry in completion.indexed_companies
            ),

            response=completion.final_answer,
            rewritten_query=completion.rewritten_query,

            rewrite_total_tokens=rewrite_usage.total_tokens,
            generation_total_tokens=generation_usage.total_tokens,

            rag_input_tokens=add_tokens(
                rewrite_usage.input_tokens,
                generation_usage.input_tokens,
            ),

            rag_output_tokens=add_tokens(
                rewrite_usage.output_tokens,
                generation_usage.output_tokens,
            ),

            rag_total_tokens=add_tokens(
                rewrite_usage.total_tokens,
                generation_usage.total_tokens,
            ),

            inference_latency=round(inference_latency, 3),
        )

        # ------------------------------------------
        # 6.4 Answer Match
        # ------------------------------------------

        evaluation_response = completion.final_answer

        if completion.status == "NoAnswerFound":
            evaluation_response = "N/A"

        row["evaluation_response"] = evaluation_response

        incomplete_index = bool(
            matched_sha1s - indexed_sha1s
        )

        coverage_ok = (
            all_routed_indexed
            and reference_coverage_verified is not False
        )

        if kind is not None:

            if incomplete_index or completion.status == "MissingIndex":
                # Incomplete knowledge base
                row["answer_match"] = None

            elif completion.status in {
                "CompanyNotFound",
                "NoRelevantChunks",
            }:
                row["answer_match"] = False

            elif not coverage_ok:
                row["answer_match"] = False

            else:
                row["answer_match"] = match_answer(
                    evaluation_response,
                    reference,
                    kind,
                )

            row["needs_review"] = (
                row["answer_match"] is not True
                or reference == "N/A"
                or reference is False
                or not expected_sha1s
            )

        # ------------------------------------------
        # 6.5 Page Hit and Page Recall
        # ------------------------------------------

        page_metrics = evaluate_pages(
            references=item["references"],
            selected_chunks=completion.selected_chunks,
        )

        row.update(page_metrics)

        if incomplete_index:
            row["page_hit"] = None
            row["page_recall"] = None

        # ------------------------------------------
        # 6.6 Record retrieved chunks
        # ------------------------------------------

        contexts = []

        for company, chunks in completion.selected_chunks.items():

            for chunk in chunks:

                contexts.append(
                    f"Company: {company}\n"
                    f"Page: {chunk.page}\n"
                    f"Content: {chunk.text}"
                )

                chunk_rows.append({
                    "question_id": question_id,
                    "user_input": question,
                    "company": company,
                    "sha1": chunk.sha1,
                    "page": chunk.page,
                    "chunk_id": chunk.id,
                    "score": chunk.score,
                    "text": chunk.text,
                })

        # ------------------------------------------
        # 6.7 Prepare RAGAS samples
        # ------------------------------------------

        if (
            evaluation_response
            and contexts
            and coverage_ok
            and reference != "N/A"
        ):

            scored_ids.append(question_id)

            samples.append({
                "user_input": question,
                "reference": reference_to_text(reference),
                "response": evaluation_response,
                "retrieved_contexts": contexts,
            })

        print(
            f"[{question_id}/{len(questions)}] "
            f"{completion.status} | "
            f"Match: {row['answer_match']} | "
            f"Page Hit: {row['page_hit']} | "
            f"Page Recall: {row['page_recall']} | "
            f"Latency: {row['inference_latency']}s",
            flush=True,
        )

    # ==================================================
    # 7. Save preliminary results
    # ==================================================

    metrics = [
        FactualCorrectness(mode="f1"),
        Faithfulness(),
        LLMContextRecall(),
        LLMContextPrecisionWithReference(),
    ]

    results = pd.DataFrame(runs).set_index("question_id")

    for metric in metrics:
        results[metric.name] = float("nan")

    results.to_csv(results_path)

    chunk_columns = [
        "question_id",
        "user_input",
        "company",
        "sha1",
        "page",
        "chunk_id",
        "score",
        "text",
    ]

    pd.DataFrame(
        chunk_rows,
        columns=chunk_columns,
    ).to_csv(
        retrieved_chunks_path,
        index=False,
    )

    # ==================================================
    # 8. RAGAS evaluation
    # ==================================================

    print(
        f"\nScoring {len(samples)} of "
        f"{len(questions)} questions with RAGAS."
    )

    if samples:

        evaluator_llm = LangchainLLMWrapper(
            ChatOpenAI(
                model="deepseek-chat",
                base_url="https://api.deepseek.com",
                api_key=os.environ["DEEPSEEK_API_KEY"],
                temperature=0,
            )
        )

        result = evaluate(
            dataset=EvaluationDataset.from_list(samples),
            metrics=metrics,
            llm=evaluator_llm,
        )

        scores = result.to_pandas()

        for metric in metrics:

            column = metric.name

            if (
                column not in scores.columns
                and column == "factual_correctness"
            ):
                column = "factual_correctness(mode=f1)"

            results.loc[scored_ids, metric.name] = (
                scores[column].to_numpy()
            )

        results.to_csv(results_path)

        print(result)

    # ==================================================
    # 9. Evaluation summary
    # ==================================================

    print("\n========== Evaluation Summary ==========")

    print(f"Total questions: {len(questions)}")

    print("\nStatus distribution:")
    print(results["status"].value_counts())

    summary_metrics = [
        "answer_match",
        "page_hit",
        "page_recall",
        "rag_input_tokens",
        "rag_output_tokens",
        "rag_total_tokens",
        "inference_latency",
    ] + [metric.name for metric in metrics]

    for metric_name in summary_metrics:

        values = pd.to_numeric(
            results[metric_name],
            errors="coerce",
        ).dropna()

        if not values.empty:

            print(
                f"{metric_name}: "
                f"{values.mean():.4f} "
                f"(n={len(values)})"
            )

    if DATASET == "challenge":

        na_rows = results[results["reference"] == "N/A"]

        na_matches = pd.to_numeric(
            na_rows["answer_match"],
            errors="coerce",
        ).dropna()

        if not na_matches.empty:
            print(
                f"N/A Agreement Rate: "
                f"{na_matches.mean():.4f} "
                f"(n={len(na_matches)})"
            )

        print(
            f"Questions needing review: "
            f"{results['needs_review'].eq(True).sum()}"
        )

    print(f"\nResults saved to: {results_path}")
    print(f"Retrieved chunks saved to: {retrieved_chunks_path}")