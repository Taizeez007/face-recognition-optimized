import logging
import sys
from typing import Optional

from decouple import config
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError


class CustomLogger:
    ERROR_LEVEL = 40
    INFO_LEVEL = 20

    def __init__(
        self,
        log_to_terminal: bool = True,
        log_to_slack: bool = False,
        slack_token: Optional[str] = None,
        slack_channel: Optional[str] = None,
    ) -> None:
        self.logger = logging.getLogger("uvicorn")
        self.logger.setLevel(logging.INFO)

        if log_to_terminal:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
            self.logger.addHandler(console_handler)

        self.log_to_slack = log_to_slack
        self.slack_client = WebClient(token=slack_token) if log_to_slack and slack_token else None
        self.slack_channel = slack_channel
        self.environment = config("ENVIRONMENT").upper()

    def log(self, level: int, message: str) -> None:
        self.logger.log(level=level, msg=message)

        # let us only send ERROR level logs to Slack
        if self.log_to_slack and level == self.ERROR_LEVEL:
            message = f"ENVIRONMENT: {self.environment}\n\n{message}"
            self.send_to_slack(message)

    def error(self, message: str) -> None:
        self.log(
            level=self.ERROR_LEVEL,
            message=message,
        )

    def info(self, message: str) -> None:
        self.log(
            level=self.INFO_LEVEL,
            message=message,
        )

    def send_to_slack(self, message: str) -> None:
        if self.slack_client and self.slack_channel:
            try:
                self.slack_client.chat_postMessage(channel=self.slack_channel, text=message)
            except SlackApiError as err:
                self.logger.error(f"Failed to send Slack message: {err.response.get('error')}")


logger = CustomLogger(
    log_to_terminal=True,
    log_to_slack=config("LOG_TO_SLACK"),
    slack_token=config("SLACK_TOKEN"),
    slack_channel=config("SLACK_CHANNEL"),
)
