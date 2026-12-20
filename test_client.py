import requests

url = "http://127.0.0.1:8000"
# url = "http://127.0.0.1:8000/"
#url = "http://127.0.0.1:8000"
# Adjust the port if your FastAPI app runs on a different one
payload = {
    "question": "What is this document about?",
    "top_k": 3
}
try:
    response = requests.post(url, json=payload, timeout=30)
    response.raise_for_status()
    data = response.json()
    print("Answer:", data["answer"])
    print("\nSources:")
    for src in data["sources"]:
        print(f"- {src['source']} (score: {src['score']})")
except requests.exceptions.RequestException as e:
    print(f"Request failed: {e}")
