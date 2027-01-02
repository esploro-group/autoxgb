"""Domain-specific templates for vertical industries.

This module provides pre-configured templates for:
- Finance: Credit scoring, fraud detection, churn prediction
- Retail: Customer segmentation, demand forecasting
- Manufacturing: Quality control, predictive maintenance
- Healthcare: Risk stratification, readmission prediction
- Logistics: Route optimization, delivery time prediction
"""

from autoxgb.templates.base import DomainTemplate
from autoxgb.templates.finance import FinanceTemplate, FraudDetectionTemplate
from autoxgb.templates.healthcare import HealthcareTemplate, ReadmissionPredictionTemplate
from autoxgb.templates.logistics import LogisticsTemplate, SupplyChainTemplate
from autoxgb.templates.manufacturing import ManufacturingTemplate, PredictiveMaintenanceTemplate
from autoxgb.templates.markets import MarketReturnTemplate, forward_returns
from autoxgb.templates.registry import TemplateRegistry, get_registry, register_template
from autoxgb.templates.retail import DemandForecastingTemplate, RetailTemplate

# Auto-register all templates
_registry = get_registry()
register_template(MarketReturnTemplate)
register_template(FinanceTemplate)
register_template(FraudDetectionTemplate)
register_template(RetailTemplate)
register_template(DemandForecastingTemplate)
register_template(ManufacturingTemplate)
register_template(PredictiveMaintenanceTemplate)
register_template(HealthcareTemplate)
register_template(ReadmissionPredictionTemplate)
register_template(LogisticsTemplate)
register_template(SupplyChainTemplate)

__all__ = [
    "DomainTemplate",
    "TemplateRegistry",
    "get_registry",
    "register_template",
    "MarketReturnTemplate",
    "forward_returns",
    "FinanceTemplate",
    "FraudDetectionTemplate",
    "RetailTemplate",
    "DemandForecastingTemplate",
    "ManufacturingTemplate",
    "PredictiveMaintenanceTemplate",
    "HealthcareTemplate",
    "ReadmissionPredictionTemplate",
    "LogisticsTemplate",
    "SupplyChainTemplate",
]
