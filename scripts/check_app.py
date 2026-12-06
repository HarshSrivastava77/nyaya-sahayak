import argparse
import json

import httpx

from nyaya.models import AskResponse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080/api")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    with httpx.Client(timeout=240) as client:
        health = client.get(args.url + "/health")
        health.raise_for_status()
        print(json.dumps({"health": health.json()}))
        if not args.live:
            return
        question = "What is the punishment for murder under Bharatiya Nyaya Sanhita Section 103?"
        for repetition in range(2):
            response = client.post(args.url + "/ask", json={"question": question})
            response.raise_for_status()
            answer = AskResponse.model_validate(response.json())
            print(
                json.dumps(
                    {
                        "attempt": repetition + 1,
                        "answer": answer.answer,
                        "cached": answer.cached,
                        "grounded": answer.grounded,
                        "latency_ms": answer.latency_ms,
                        "cost_inr": str(answer.cost_inr),
                        "trace": [event.node for event in answer.trace],
                        "citations": [item.model_dump() for item in answer.citations],
                    }
                )
            )


if __name__ == "__main__":
    main()
