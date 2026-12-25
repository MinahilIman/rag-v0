# eval.py: test search on 20 questions. v0 = meaning search, v1 = meaning + keyword search
import json  # to read .json files
import os  # to read the API key

from dotenv import load_dotenv  # loads the .env file
from google import genai  # Gemini library
from rank_bm25 import BM25Okapi  # keyword search (BM25)

from ask import cosine, embed  # reuse two functions from your RAG


def search_v0(question, vector, chunks):  # v0: search by meaning only
    scores = []  # empty list for scores
    for chunk in chunks:  # go through every chunk
        scores.append(cosine(vector, chunk["vector"]))  # how close in meaning
    order = list(range(len(chunks)))  # chunk numbers: 0, 1, 2, ...
    order.sort(key=lambda i: scores[i], reverse=True)  # best score first
    return order  # chunk numbers from best to worst


def search_v1(question, vector, chunks):  # v1: meaning + keywords
    texts = []  # empty list for chunk words
    for chunk in chunks:  # go through every chunk
        texts.append(chunk["text"].lower().split())  # small letters, split into words
    scores = BM25Okapi(texts).get_scores(question.lower().split())  # keyword scores
    keyword_order = list(range(len(chunks)))  # chunk numbers
    keyword_order.sort(key=lambda i: scores[i], reverse=True)  # best keyword match first
    meaning_order = search_v0(question, vector, chunks)  # the v0 order

    points = [0] * len(chunks)  # every chunk starts with 0 points
    for order in [meaning_order, keyword_order]:  # use both lists
        for position, i in enumerate(order, start=1):  # position 1 is the best
            points[i] += 1 / (60 + position)  # higher position gets more points (RRF)
    final_order = list(range(len(chunks)))  # chunk numbers
    final_order.sort(key=lambda i: points[i], reverse=True)  # most points first
    return final_order  # the merged order


def is_found(source, top_chunks):  # did search bring back this answer?
    for chunk in top_chunks:  # look at each retrieved chunk
        same_file = chunk["file"] == source["file"]  # correct document?
        has_quote = source["quote"].lower() in chunk["text"].lower()  # answer text inside?
        if same_file and has_quote:  # both must be true
            return True  # found
    return False  # not found


load_dotenv()  # read .env
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])  # connect to Gemini
with open("index.json", encoding="utf-8") as f:  # open your saved chunks
    chunks = json.load(f)["chunks"]  # load them
with open("golden.json", encoding="utf-8") as f:  # open the 20 questions
    golden = json.load(f)  # load them

questions = []  # questions we can score
for item in golden:  # go through all 20
    if item["sources"]:  # must_refuse has no source, so skip it
        questions.append(item)  # keep the others

texts = [item["question"] for item in questions]  # only the question text
vectors = embed(client, texts, "RETRIEVAL_QUERY")  # turn questions into vectors

report = ""  # the text we will save
for name, search in [("v0", search_v0), ("v1", search_v1)]:  # run both versions
    hits = 0  # number of correct questions
    by_type = {}  # score for each question type
    misses = ""  # list of failed questions
    for item, vector in zip(questions, vectors):  # each question with its vector
        order = search(item["question"], vector, chunks)  # run the search
        top = [chunks[i] for i in order[:5]]  # take the best 5 chunks
        found_all = all(is_found(s, top) for s in item["sources"])  # every answer found?
        kind = item["type"]  # question type
        if kind not in by_type:  # first time seeing this type
            by_type[kind] = [0, 0]  # [correct, total]
        by_type[kind][1] += 1  # add to total
        if found_all:  # if it passed
            hits += 1  # add to overall score
            by_type[kind][0] += 1  # add to type score
        else:  # if it failed
            ids = ", ".join(chunk["id"] for chunk in top)  # what came back instead
            misses += f"- {item['question']}\n  got: {ids}\n"  # write it down

    report += f"\n## {name}: recall@5 = {hits}/{len(questions)} = {hits / len(questions):.2f}\n"  # score
    for kind, (correct, total) in by_type.items():  # each type
        report += f"- {kind}: {correct}/{total}\n"  # its score
    report += "\nMisses:\n" + misses  # add failed questions

print(report)  # show on screen
with open("results.md", "w", encoding="utf-8") as f:  # create results.md
    f.write(report)  # save the report
