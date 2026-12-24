"""Conversational AI interface for AutoXGBoost.

This module provides a natural language interface to AutoXGBoost operations,
allowing users to train models, generate forecasts, and analyze results through conversation.
"""

import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


class Intent(Enum):
    """User intent types."""

    TRAIN_MODEL = "train_model"
    FORECAST = "forecast"
    EXPLAIN = "explain"
    ANALYZE_DATA = "analyze_data"
    TUNE_PARAMETERS = "tune_parameters"
    COMPARE_MODELS = "compare_models"
    HELP = "help"
    UNKNOWN = "unknown"


@dataclass
class Message:
    """Conversation message."""

    role: str  # "user" or "assistant"
    content: str
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class ConversationContext:
    """Context for ongoing conversation."""

    dataset: Optional[pd.DataFrame] = None
    dataset_name: Optional[str] = None
    target_column: Optional[str] = None
    timestamp_column: Optional[str] = None
    task_type: Optional[str] = None  # classification, regression, forecasting
    trained_model: Optional[Any] = None
    last_results: Optional[Dict] = None
    conversation_history: List[Message] = field(default_factory=list)

    def __post_init__(self):
        if self.conversation_history is None:
            self.conversation_history = []


class ConversationalAssistant:
    """
    Conversational AI assistant for AutoXGBoost.

    Provides natural language interface for:
    - Training models
    - Generating forecasts
    - Analyzing data
    - Explaining predictions
    - Tuning hyperparameters

    Example:
        >>> assistant = ConversationalAssistant()
        >>> response = assistant.chat("Train a classifier on my customer data")
        >>> print(response['message'])
    """

    def __init__(
        self,
        llm_provider: str = "local",
        api_key: Optional[str] = None,
        context_window: int = 10,
        *,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        azure_endpoint: Optional[str] = None,
        deployment: Optional[str] = None,
        api_version: Optional[str] = None,
    ):
        """Use local rules unless a provider is explicitly selected.

        Remote providers receive only the current message. The context window
        controls local history, never the text sent to a provider. Set model for
        gpt4, claude, bedrock and openai-compatible. For azure-openai, supply
        the deployment name, azure_endpoint and api_version instead.
        """
        if (
            isinstance(context_window, bool)
            or not isinstance(context_window, int)
            or context_window < 0
        ):
            raise ValueError("context_window must be a non-negative integer")
        self.llm_provider = llm_provider
        self.api_key = api_key
        self.context_window = context_window
        self.context = ConversationContext()
        if llm_provider == "local":
            return

        if base_url is not None and llm_provider != "openai-compatible":
            raise ValueError("base_url requires the openai-compatible provider")
        if llm_provider == "openai-compatible":
            base_url = base_url or os.getenv("AUTOXGB_LLM_BASE_URL")
            model = model or os.getenv("AUTOXGB_LLM_MODEL")
            # A keyless server still needs a placeholder for the SDK. Never
            # let the client pick up a vendor key for a custom endpoint.
            api_key = api_key or os.getenv("AUTOXGB_LLM_API_KEY") or "local"
            if not base_url:
                raise ValueError("openai-compatible requires base_url")
        elif llm_provider == "azure-openai":
            if not (azure_endpoint and deployment and api_version):
                raise ValueError("azure-openai requires azure_endpoint, deployment and api_version")
            model = deployment
        elif llm_provider not in ("gpt4", "claude", "bedrock"):
            raise ValueError(f"Unknown LLM provider: {llm_provider}")

        if not model:
            raise ValueError(f"{llm_provider} requires a model")
        self.model = model
        self.llm_client = self._init_llm(api_key, base_url, azure_endpoint, api_version)

    def _init_llm(
        self,
        api_key: Optional[str],
        base_url: Optional[str],
        azure_endpoint: Optional[str],
        api_version: Optional[str],
    ) -> Any:
        """Import only the selected provider's optional SDK."""
        if self.llm_provider == "bedrock":
            import boto3

            return boto3.client("bedrock-runtime")
        if self.llm_provider == "claude":
            import anthropic

            return anthropic.Anthropic(api_key=api_key)

        import openai

        if self.llm_provider == "azure-openai":
            return openai.AzureOpenAI(
                api_key=api_key, azure_endpoint=azure_endpoint, api_version=api_version
            )
        if self.llm_provider == "openai-compatible":
            return openai.OpenAI(api_key=api_key, base_url=base_url)
        return openai.OpenAI(api_key=api_key)

    def chat(self, user_message: str) -> Dict[str, Any]:
        """
        Process user message and return response.

        Args:
            user_message: User's natural language input

        Returns:
            Dictionary with:
                - message: Assistant's response text
                - intent: Detected intent
                - actions: List of suggested actions
                - data: Any data to display
        """
        # Detect intent
        intent, parameters = self._detect_intent(user_message)

        # Generate response based on intent
        response = self._generate_response(intent, parameters, user_message)

        # If the provider raises, leave the previous turns intact.
        self.context.conversation_history.append(Message(role="user", content=user_message))
        self.context.conversation_history.append(
            Message(
                role="assistant",
                content=response["message"],
                metadata={"intent": intent.value, "parameters": parameters},
            )
        )

        # Trim history to context window. A window of 0 keeps no history:
        # history[-0:] would be the whole list, so clear it explicitly.
        limit = self.context_window * 2
        if len(self.context.conversation_history) > limit:
            self.context.conversation_history = (
                self.context.conversation_history[-limit:] if limit else []
            )

        return response

    def _detect_intent(self, message: str) -> Tuple[Intent, Dict[str, Any]]:
        """
        Detect user intent from message.

        Args:
            message: User message

        Returns:
            Tuple of (Intent, parameters dict)
        """
        message_lower = message.lower()
        parameters = {}

        # Training intents
        if any(word in message_lower for word in ["train", "build", "create model", "fit"]):
            if any(
                word in message_lower for word in ["forecast", "predict", "time series", "temporal"]
            ):
                intent = Intent.FORECAST
                parameters["action"] = "train"
            elif any(word in message_lower for word in ["classif", "churn", "detect"]):
                intent = Intent.TRAIN_MODEL
                parameters["task"] = "classification"
            elif any(word in message_lower for word in ["regress", "estimate", "predict value"]):
                intent = Intent.TRAIN_MODEL
                parameters["task"] = "regression"
            else:
                intent = Intent.TRAIN_MODEL
                parameters["task"] = "auto"

        # Forecasting intents
        elif any(word in message_lower for word in ["forecast", "predict future", "project"]):
            intent = Intent.FORECAST
            parameters["action"] = "predict"

        # Explanation intents
        elif any(
            word in message_lower
            for word in ["explain", "why", "interpret", "shap", "feature importance"]
        ):
            intent = Intent.EXPLAIN

        # Data analysis intents
        elif any(
            word in message_lower
            for word in ["analyze", "explore", "show data", "statistics", "summary"]
        ):
            intent = Intent.ANALYZE_DATA

        # Tuning intents
        elif any(
            word in message_lower for word in ["tune", "optimize", "hyperparameter", "improve"]
        ):
            intent = Intent.TUNE_PARAMETERS

        # Comparison intents
        elif any(
            word in message_lower for word in ["compare", "difference", "better", "versus", "vs"]
        ):
            intent = Intent.COMPARE_MODELS

        # Help intents
        elif any(word in message_lower for word in ["help", "how to", "what can", "guide"]):
            intent = Intent.HELP

        else:
            intent = Intent.UNKNOWN

        # Extract common parameters
        parameters.update(self._extract_parameters(message))

        return intent, parameters

    def _extract_parameters(self, message: str) -> Dict[str, Any]:
        """Extract parameters from message."""
        params = {}

        # Extract file references
        csv_match = re.search(r"(\w+\.csv)", message)
        if csv_match:
            params["file"] = csv_match.group(1)

        # Extract column names (quoted strings)
        columns = re.findall(r'[\'"](\w+)[\'"]', message)
        if columns:
            if len(columns) >= 1:
                params["target"] = columns[0]
            if len(columns) >= 2:
                params["timestamp"] = columns[1]

        # Extract numbers (for horizon, steps, etc.)
        numbers = re.findall(r"\b(\d+)\b", message)
        if numbers:
            # Common patterns: "30 days", "7 steps", "100 trials"
            for i, num in enumerate(numbers):
                if i < len(message.split()):
                    next_word = message.split()[min(i + 1, len(message.split()) - 1)].lower()
                    if next_word in ["day", "days", "step", "steps"]:
                        params["horizon"] = int(num)
                    elif next_word in ["trial", "trials", "iteration", "iterations"]:
                        params["n_trials"] = int(num)

        return params

    def _generate_response(
        self, intent: Intent, parameters: Dict[str, Any], user_message: str
    ) -> Dict[str, Any]:
        """
        Generate response based on intent.

        Args:
            intent: Detected intent
            parameters: Extracted parameters
            user_message: Original user message

        Returns:
            Response dictionary
        """
        response = self._generate_local_response(intent, parameters, user_message)
        if self.llm_provider != "local":
            # Actions and previews stay local. Only the text comes from the provider.
            response["message"] = self._generate_llm_response(user_message)
        return response

    def _generate_local_response(
        self, intent: Intent, parameters: Dict[str, Any], user_message: str
    ) -> Dict[str, Any]:
        """Generate response using local rules (no LLM)."""

        if intent == Intent.TRAIN_MODEL:
            return self._handle_train_model(parameters)

        elif intent == Intent.FORECAST:
            if parameters.get("action") == "train":
                return self._handle_train_forecaster(parameters)
            else:
                return self._handle_generate_forecast(parameters)

        elif intent == Intent.EXPLAIN:
            return self._handle_explain(parameters)

        elif intent == Intent.ANALYZE_DATA:
            return self._handle_analyze_data(parameters)

        elif intent == Intent.TUNE_PARAMETERS:
            return self._handle_tune(parameters)

        elif intent == Intent.COMPARE_MODELS:
            return self._handle_compare(parameters)

        elif intent == Intent.HELP:
            return self._handle_help()

        else:
            return {
                "message": "I'm not sure what you'd like me to do. Try asking me to:\n"
                "- Train a model\n"
                "- Generate a forecast\n"
                "- Explain predictions\n"
                "- Analyze your data\n"
                "- Tune hyperparameters\n"
                "Or ask for 'help' to see more options.",
                "intent": "unknown",
                "actions": [],
                "suggestions": ["help", "analyze data", "train model"],
            }

    def _handle_train_model(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Handle model training request."""
        task = parameters.get("task", "auto")

        if self.context.dataset is not None:
            dataset_info = f"I see you have a dataset loaded with {len(self.context.dataset)} rows and {len(self.context.dataset.columns)} columns."
        else:
            dataset_info = "No dataset loaded yet."

        message = f"I'll help you train a {task} model.\n\n{dataset_info}\n\n"

        if self.context.dataset is not None:
            message += "Next steps:\n"
            message += "1. Select target column\n"
            message += "2. Configure preprocessing\n"
            message += "3. Start training\n\n"
            message += "Would you like to proceed with default settings or customize?"

            actions = [
                {"type": "train", "label": "Train with defaults", "params": {"task": task}},
                {"type": "configure", "label": "Customize settings", "params": {"task": task}},
            ]
        else:
            message += "Please load a dataset first. You can:\n"
            message += "- Upload a CSV file\n"
            message += "- Provide a file path\n"
            message += "- Use a sample dataset"

            actions = [
                {"type": "upload", "label": "Upload CSV"},
                {"type": "browse", "label": "Browse files"},
            ]

        return {"message": message, "intent": "train_model", "actions": actions, "data": None}

    def _handle_train_forecaster(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Handle forecaster training request."""
        horizon = parameters.get("horizon", 7)

        message = f"I'll train a temporal forecaster with a {horizon}-step horizon.\n\n"

        if self.context.dataset is not None:
            message += f"Dataset: {len(self.context.dataset)} rows\n"
            message += f"Columns: {', '.join(self.context.dataset.columns.tolist())}\n\n"
            message += "Please specify:\n"
            message += "- Timestamp column (for temporal features)\n"
            message += "- Target column (what to forecast)\n"

            actions = [
                {"type": "select_columns", "label": "Select columns"},
                {
                    "type": "train_forecast",
                    "label": "Start training",
                    "params": {"horizon": horizon},
                },
            ]
        else:
            message += "Please load a time-series dataset first."
            actions = [{"type": "upload", "label": "Upload CSV"}]

        return {"message": message, "intent": "forecast", "actions": actions, "data": None}

    def _handle_generate_forecast(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Handle forecast generation request."""
        steps = parameters.get("horizon", 30)

        if self.context.trained_model is None:
            return {
                "message": "No trained forecaster found. Please train a model first.",
                "intent": "forecast",
                "actions": [{"type": "train_forecast", "label": "Train forecaster"}],
                "data": None,
            }

        message = f"Generating {steps}-step forecast with prediction intervals...\n\n"
        message += "This will include:\n"
        message += "- Point forecasts\n"
        message += "- 95% prediction intervals\n"
        message += "- Feature importance analysis"

        return {
            "message": message,
            "intent": "forecast",
            "actions": [
                {"type": "generate_forecast", "label": "Generate", "params": {"steps": steps}},
                {"type": "customize", "label": "Customize settings"},
            ],
            "data": None,
        }

    def _handle_explain(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Handle explanation request."""
        if self.context.trained_model is None:
            return {
                "message": "No trained model found. Train a model first to get explanations.",
                "intent": "explain",
                "actions": [{"type": "train", "label": "Train model"}],
                "data": None,
            }

        message = "I'll generate SHAP explanations for your model.\n\n"
        message += "This will show:\n"
        message += "- Feature importance ranking\n"
        message += "- Individual prediction explanations\n"
        message += "- Interaction effects"

        return {
            "message": message,
            "intent": "explain",
            "actions": [
                {"type": "shap_summary", "label": "Generate SHAP summary"},
                {"type": "feature_importance", "label": "Show feature importance"},
            ],
            "data": None,
        }

    def _handle_analyze_data(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Handle data analysis request."""
        if self.context.dataset is None:
            return {
                "message": "No dataset loaded. Please load a dataset first.",
                "intent": "analyze",
                "actions": [{"type": "upload", "label": "Upload CSV"}],
                "data": None,
            }

        df = self.context.dataset
        message = "**Dataset Summary**\n\n"
        message += f"- Rows: {len(df):,}\n"
        message += f"- Columns: {len(df.columns)}\n"
        message += f"- Memory: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB\n\n"

        # Data types
        message += "**Column Types:**\n"
        for dtype, count in df.dtypes.value_counts().items():
            message += f"- {dtype}: {count} columns\n"

        # Missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            message += f"\n**Missing Values:** {missing.sum()} total\n"

        return {
            "message": message,
            "intent": "analyze",
            "actions": [
                {"type": "show_stats", "label": "Show statistics"},
                {"type": "show_correlations", "label": "Show correlations"},
                {"type": "detect_issues", "label": "Detect issues"},
            ],
            "data": df.head(),
        }

    def _handle_tune(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Handle hyperparameter tuning request."""
        message = "I'll help you optimize hyperparameters.\n\n"
        message += "You can:\n"
        message += "- Use interactive sliders to adjust parameters\n"
        message += "- Run automated optimization with Optuna\n"
        message += "- Compare multiple configurations"

        return {
            "message": message,
            "intent": "tune",
            "actions": [
                {"type": "interactive_tune", "label": "Interactive tuning"},
                {"type": "auto_tune", "label": "Automated optimization"},
            ],
            "data": None,
        }

    def _handle_compare(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Handle model comparison request."""
        message = "I'll help you compare models.\n\n"
        message += "Available comparisons:\n"
        message += "- Side-by-side metrics\n"
        message += "- Feature importance differences\n"
        message += "- Performance over time"

        return {
            "message": message,
            "intent": "compare",
            "actions": [
                {"type": "compare_metrics", "label": "Compare metrics"},
                {"type": "compare_features", "label": "Compare features"},
            ],
            "data": None,
        }

    def _handle_help(self) -> Dict[str, Any]:
        """Handle help request."""
        message = """**AutoXGBoost Conversational Assistant**

I can help you with:

**Training:**
- "Train a classifier on my data"
- "Build a forecasting model"
- "Create a regression model for sales prediction"

**Forecasting:**
- "Generate a 30-day forecast"
- "Predict the next 7 steps"
- "Forecast with confidence intervals"

**Analysis:**
- "Analyze my dataset"
- "Show data statistics"
- "Explain this prediction"
- "What features are most important?"

**Optimization:**
- "Tune hyperparameters"
- "Optimize the model"
- "Compare different configurations"

Just ask naturally, and I'll guide you through the process!
"""

        return {"message": message, "intent": "help", "actions": [], "data": None}

    def _generate_llm_response(self, user_message: str) -> str:
        """Send only the current user message, without any local context."""
        messages = [{"role": "user", "content": user_message}]
        text: Optional[str]
        if self.llm_provider == "bedrock":
            result = self.llm_client.converse(
                modelId=self.model,
                messages=[{"role": "user", "content": [{"text": user_message}]}],
            )
            blocks = result["output"]["message"]["content"]
            text = "\n".join(block["text"] for block in blocks if "text" in block)
        elif self.llm_provider == "claude":
            message = self.llm_client.messages.create(
                model=self.model, messages=messages, max_tokens=1024
            )
            text = "\n".join(block.text for block in message.content if block.type == "text")
        else:
            completion = self.llm_client.chat.completions.create(
                model=self.model, messages=messages
            )
            text = completion.choices[0].message.content if completion.choices else None
        if not text:
            raise ValueError(f"{self.llm_provider} returned no text")
        return text

    def load_dataset(self, dataframe: pd.DataFrame, name: Optional[str] = None):
        """Load a dataset into context."""
        self.context.dataset = dataframe
        self.context.dataset_name = name or "dataset"

    def set_target(self, column: str):
        """Set target column."""
        self.context.target_column = column

    def set_timestamp(self, column: str):
        """Set timestamp column."""
        self.context.timestamp_column = column

    def get_context(self) -> ConversationContext:
        """Get current conversation context."""
        return self.context
