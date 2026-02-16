from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class PromptVariant:
    """
    Represents a single prompt variation used in the experiment.
    
    Attributes:
        name: Identifier for the variation (e.g., 'baseline', 'tone_formal')
        prompt: Fully constructed prompt text
    """
    name: str
    prompt: str


def build_variants(base_prompt: str, variant_specs: List[Dict]) -> List[PromptVariant]:
    """
    Build prompt variations from a base prompt and template specifications.

    Parameters
    ----------
    base_prompt : str
        The core instruction to test.
    variant_specs : List[Dict]
        List of dictionaries containing:
            - name: unique identifier for the variation
            - template: template string containing {base} placeholder

    Returns
    -------
    List[PromptVariant]
        List of fully constructed prompt variants.
    """
    variants: List[PromptVariant] = []

    for spec in variant_specs:
        if "name" not in spec or "template" not in spec:
            raise ValueError(
                "Each variant spec must contain 'name' and 'template' keys."
            )

        name = spec["name"]
        template = spec["template"]

        if "{base}" not in template:
            raise ValueError(
                f"Template for variant '{name}' must include '{{base}}' placeholder."
            )

        prompt = template.format(base=base_prompt)

        variants.append(PromptVariant(name=name, prompt=prompt))

    return variants
