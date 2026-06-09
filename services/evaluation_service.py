from agents.critic_agent import CriticAgent


class EvaluationService:
    _instance: "EvaluationService | None" = None

    critic: CriticAgent

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

            cls._instance.critic = CriticAgent()

        return cls._instance

    def review(
        self,
        question: str,
        answer: str,
        context: str,
    ) -> str:
        return self.critic.review(
            question=question,
            answer=answer,
            context=context,
        )

    def improve(
        self,
        question: str,
        answer: str,
        context: str,
    ) -> str:
        return self.critic.improve_answer(
            question=question,
            answer=answer,
            context=context,
        )