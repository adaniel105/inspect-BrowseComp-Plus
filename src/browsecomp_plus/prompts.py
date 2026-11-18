"""Prompts for BrowseComp-Plus.

The query templates and the grader are copied from the upstream
BrowseComp-Plus repository (search_agent/prompts.py). The grader is also the
BrowseComp grader from inspect_evals/browse_comp/prompts.py.
"""

# BrowseComp-Plus search prompt with the optional get_document tool.
QUERY_TEMPLATE = """
You are a deep research agent. You need to answer the given question by interacting with a search engine, using the search and get_document tools provided. Please perform reasoning and use the tools step by step, in an interleaved manner. You may use the search and get_document tools multiple times.

Question: {Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer. For this explanation section only, you should cite your evidence documents inline by enclosing their docids in square brackets [] at the end of sentences. For example, [20].}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()

# BrowseComp-Plus search prompt used by the main results, with search only.
QUERY_TEMPLATE_NO_GET_DOCUMENT = """
You are a deep research agent. You need to answer the given question by interacting with a search engine, using the search tool provided. Please perform reasoning and use the tool step by step, in an interleaved manner. You may use the search tool multiple times.

Question: {Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer. For this explanation section only, you should cite your evidence documents inline by enclosing their docids in square brackets [] at the end of sentences. For example, [20].}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()

# BrowseComp-Plus oracle prompt: all evidence documents are supplied, no tools.
QUERY_TEMPLATE_ORACLE = """
I will give you a question and a set of evidence documents, which contains all the necessary information to answer the question. You need to reason and answer the question based on these evidence documents, step by step.

Question: {Question}

Evidence documents:
{EvidenceDocuments}

Your final answer should be in the following format:
Exact Answer: {{your succinct, final answer}}
""".strip()

# From BrowseComp-Plus scripts_evaluation/evaluate_run.py and
# inspect_evals/browse_comp/prompts.py.
GRADER_TEMPLATE = r"""
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\%| and 100|\%| from [response]. Put 100 if there is no confidence score available.
""".strip()
