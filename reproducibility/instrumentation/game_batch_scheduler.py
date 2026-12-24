"""Job-local barrier: all requests in a controlled wave arrive before admission."""
import re
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

class SlotScheduler(AsyncScheduler):
    def add_request(self, request):
        ticket = re.search(r"w(\d+)s(\d+)n(\d+)g([01])z", request.request_id)
        if ticket is None or ticket[4] == "0":
            return super().add_request(request)
        wave, slot, width = map(int, ticket.groups()[:3])
        if not hasattr(self, "_holding"):
            self._holding = {}
        group = self._holding.setdefault(wave, {})
        assert slot not in group and 0 <= slot < width <= 8
        group[slot] = request
        if len(group) == width:
            del self._holding[wave]
            for i in range(width):
                super().add_request(group[i])
