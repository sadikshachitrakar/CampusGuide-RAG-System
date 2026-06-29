from campusguide.config import settings


class LocalResponder:
    def invoke(self, prompt: str) -> str:
        sections = prompt.split("Evidence:", 1)
        if len(sections) == 2:
            evidence = sections[1].strip()
        else:
            evidence = prompt.strip()

        if not evidence or "No matching" in evidence or "No relevant" in evidence:
            return (
                "I could not confirm the answer from the available sources. "
                "Please check the official university source or contact the relevant office."
            )

        evidence = evidence[:1800].strip()
        return (
            "Based on the available sources, the relevant information is:\n\n"
            f"{evidence}\n\n"
            "Please verify time-sensitive details with the official university office."
        )


def get_llm():
    provider = settings.llm_provider.lower().strip()

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.model_name,
            temperature=0,
            api_key=settings.openai_api_key,
        )

    return LocalResponder()


def call_llm(prompt: str) -> str:
    model = get_llm()
    result = model.invoke(prompt)

    if isinstance(result, str):
        return result

    return getattr(result, "content", str(result))
