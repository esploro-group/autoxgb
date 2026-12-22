"""Template registry for managing domain templates."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import pandas as pd

from autoxgb.templates.base import DomainTemplate


class TemplateRegistry:
    """Central registry for domain-specific templates.

    Manages template discovery, instantiation, and metadata.
    """

    def __init__(self):
        """Initialize template registry."""
        self._templates: Dict[str, Type[DomainTemplate]] = {}
        self._instances: Dict[str, DomainTemplate] = {}

    def register(self, template_class: Type[DomainTemplate]) -> None:
        """Register a template class.

        Args:
            template_class: Template class to register
        """
        # Instantiate to get metadata
        instance = template_class()  # type: ignore[call-arg]  # concrete templates take no init args
        template_name = instance.template_name

        self._templates[template_name] = template_class
        self._instances[template_name] = instance

    def get_template(self, template_name: str) -> DomainTemplate:
        """Get a template instance by name.

        Args:
            template_name: Template identifier

        Returns:
            Template instance

        Raises:
            ValueError: If template not found
        """
        if template_name not in self._instances:
            raise ValueError(
                f"Template '{template_name}' not found. "
                f"Available: {', '.join(self.list_templates())}"
            )

        return self._instances[template_name]

    def list_templates(self) -> List[str]:
        """List all registered template names.

        Returns:
            List of template names
        """
        return list(self._templates.keys())

    def get_templates_by_domain(self, domain: str) -> List[DomainTemplate]:
        """Get all templates for a specific domain.

        Args:
            domain: Domain name (e.g., 'finance', 'retail')

        Returns:
            List of templates in the domain
        """
        return [
            template
            for template in self._instances.values()
            if template.domain.lower() == domain.lower()
        ]

    def get_templates_by_use_case(self, use_case: str) -> List[DomainTemplate]:
        """Get all templates for a specific use case.

        Args:
            use_case: Use case name

        Returns:
            List of templates for the use case
        """
        return [
            template
            for template in self._instances.values()
            if template.use_case.lower() == use_case.lower()
        ]

    def get_template_info(self, template_name: Optional[str] = None) -> pd.DataFrame:
        """Get information about templates.

        Args:
            template_name: Specific template name, or None for all

        Returns:
            DataFrame with template information
        """
        if template_name:
            templates = [self.get_template(template_name)]
        else:
            templates = list(self._instances.values())

        info = []
        for template in templates:
            info.append(
                {
                    "template_name": template.template_name,
                    "domain": template.domain,
                    "use_case": template.use_case,
                    "description": template.description,
                    "required_features": len(template.required_features),
                    "optional_features": len(template.optional_features),
                    "evaluation_metrics": len(template.evaluation_metrics),
                    "sensitive_columns": len(template.sensitive_columns),
                }
            )

        return pd.DataFrame(info)

    def recommend_template(
        self,
        data: pd.DataFrame,
        domain: Optional[str] = None,
        use_case: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Recommend templates based on data and requirements.

        When both ``domain`` and ``use_case`` are provided, both filters are
        applied (case-insensitively).

        Args:
            data: Input DataFrame
            domain: Preferred domain (optional)
            use_case: Preferred use case (optional)

        Returns:
            List of recommended templates with match scores
        """
        recommendations = []

        # Filter by domain and/or use_case if specified (case-insensitive)
        candidates = list(self._instances.values())
        if domain:
            domain_lower = domain.lower()
            candidates = [t for t in candidates if t.domain.lower() == domain_lower]
        if use_case:
            use_case_lower = use_case.lower()
            candidates = [t for t in candidates if t.use_case.lower() == use_case_lower]

        # Score each template
        for template in candidates:
            validation = template.validate_data(data)

            # Calculate match score
            total_features = len(template.required_features) + len(template.optional_features)
            if total_features == 0:
                match_score = 0.0
            else:
                missing = len(validation["missing_required"]) + len(validation["missing_optional"])
                match_score = (total_features - missing) / total_features

            recommendations.append(
                {
                    "template_name": template.template_name,
                    "domain": template.domain,
                    "use_case": template.use_case,
                    "match_score": round(match_score * 100, 2),
                    "valid": validation["valid"],
                    "missing_required": validation["missing_required"],
                    "missing_optional": validation["missing_optional"],
                }
            )

        # Sort by match score
        recommendations.sort(key=lambda x: x["match_score"], reverse=True)

        return recommendations

    def generate_catalog(self) -> str:
        """Generate template catalog report.

        Returns:
            Markdown-formatted catalog
        """
        catalog = """# Domain Template Catalog

This catalog lists all available domain-specific templates in AutoXGBoost.

"""

        # Group by domain
        domains: Dict[str, List[DomainTemplate]] = {}
        for template in self._instances.values():
            if template.domain not in domains:
                domains[template.domain] = []
            domains[template.domain].append(template)

        for domain, templates in sorted(domains.items()):
            catalog += f"\n## {domain.title()} Domain\n\n"

            for template in sorted(templates, key=lambda t: t.template_name):
                catalog += f"### {template.template_name}\n\n"
                catalog += f"**Use Case:** {template.use_case}\n\n"
                catalog += f"**Description:** {template.description}\n\n"
                catalog += f"**Required Features:** {len(template.required_features)}\n\n"
                catalog += f"**Optional Features:** {len(template.optional_features)}\n\n"
                metrics = ", ".join(template.evaluation_metrics) or "none"
                catalog += f"**Headline Metrics:** {metrics}\n\n"

        return catalog

    def save_catalog(self, output_path: Path) -> Path:
        """Save template catalog to file.

        Args:
            output_path: Path to save catalog

        Returns:
            Path to saved catalog
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        catalog = self.generate_catalog()
        output_path.write_text(catalog, encoding="utf-8")
        return output_path


# Global registry instance
_registry = TemplateRegistry()


def get_registry() -> TemplateRegistry:
    """Get the global template registry.

    Returns:
        Global TemplateRegistry instance
    """
    return _registry


def register_template(template_class: Type[DomainTemplate]) -> None:
    """Register a template with the global registry.

    Args:
        template_class: Template class to register
    """
    _registry.register(template_class)
