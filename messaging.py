"""Small message bus abstraction with duplicate delivery suppression."""
import json, logging
from collections import defaultdict
from typing import Callable, Protocol
from schemas import SubtaskRequest, SubtaskResponse

class MessageBus(Protocol):
    def publish(self, topic: str, message_id: str, payload: dict) -> None: ...
    def subscribe(self, topic: str, handler: Callable[[dict], None]) -> None: ...

class InMemoryBus:
    def __init__(self): self.handlers = defaultdict(list); self.seen = set(); self.logger = logging.getLogger(__name__)
    def publish(self, topic: str, message_id: str, payload: dict) -> None:
        if not topic or not message_id: raise ValueError("topic and message_id are required")
        key = (topic, message_id)
        if key in self.seen:
            self.logger.debug("duplicate message dropped: %s", message_id); return
        self.seen.add(key)
        for handler in list(self.handlers[topic]): handler(payload)
    def subscribe(self, topic: str, handler: Callable[[dict], None]) -> None:
        if not topic: raise ValueError("topic is required")
        self.handlers[topic].append(handler)

class PubSubBus:
    """Google Pub/Sub transport; topics/subscriptions must be provisioned by deployment."""
    def __init__(self, project_id: str, timeout_seconds: float = 10.0):
        from google.cloud import pubsub_v1
        self.publisher = pubsub_v1.PublisherClient(); self.subscriber = pubsub_v1.SubscriberClient()
        self.project_id = project_id; self.timeout = timeout_seconds; self.seen = set()
    def publish(self, topic: str, message_id: str, payload: dict) -> None:
        from google.api_core.retry import Retry
        path = self.publisher.topic_path(self.project_id, topic)
        future = self.publisher.publish(path, json.dumps(payload).encode(), message_id=message_id)
        future.result(timeout=self.timeout)
    def subscribe(self, topic: str, handler: Callable[[dict], None]) -> None:
        path = self.subscriber.subscription_path(self.project_id, topic)
        def receive(message):
            mid = message.attributes.get("message_id", message.message_id)
            if mid not in self.seen:
                self.seen.add(mid)
                try: handler(json.loads(message.data.decode()))
                finally: message.ack()
            else: message.ack()
        self.subscriber.subscribe(path, callback=receive, timeout=self.timeout)

def make_bus(bus_type: str, project_id: str | None = None, timeout_seconds: float = 10.0) -> MessageBus:
    if bus_type == "memory": return InMemoryBus()
    if bus_type == "pubsub":
        if not project_id: raise ValueError("GCP_PROJECT is required when BUS_TYPE=pubsub")
        return PubSubBus(project_id, timeout_seconds)
    raise ValueError("BUS_TYPE must be 'memory' or 'pubsub'")
