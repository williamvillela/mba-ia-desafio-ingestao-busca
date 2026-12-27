from config import chat_model, vector_store
from search import search_prompt


def main():
    store = vector_store()
    model = chat_model()
    print("Digite 'sair' para encerrar.")
    while True:
        try:
            question = input("PERGUNTA: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"sair", "exit", "quit"}:
            break
        if not question:
            continue
        prompt = search_prompt(question, store)
        answer = model.invoke(prompt).content if prompt else "Não tenho informações necessárias para responder sua pergunta."
        print(f"RESPOSTA: {answer}\n")

if __name__ == "__main__":
    main()