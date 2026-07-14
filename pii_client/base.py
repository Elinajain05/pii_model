from abc import ABC, abstractmethod


class PIIClient(ABC):
    @abstractmethod
    def on_prompt(self, text: str) -> dict:
        """
        Called before prompt goes to LLM.
        1. POST /v1/pii/detect { text }
        2. Apply masking strategy per entity risk_score
        3. Store session_map in client memory
        Returns: { masked_text: str, session_map: dict }
        """

    @abstractmethod
    def on_response(self, text: str, session_map: dict) -> str:
        """
        Called after LLM responds.
        Swap [TYPE_N] placeholders back using session_map.
        Returns: restored text string
        """
