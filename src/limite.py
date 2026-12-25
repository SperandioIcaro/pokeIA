"""Limite de pedidos por minuto de cada endereço de IP, para ninguém gastar a cota da API na nuvem.

Só liga com LIMITE_POR_MINUTO maior que 0 (no PC fica desligado). A câmera automática do app faz ~3 leituras por
segundo, então use pelo menos 200. Conta na memória: serve porque a nuvem roda uma máquina só (--max-instances=1).
"""
import os
import threading
import time
from collections import Counter

LIMITE = int(os.getenv("LIMITE_POR_MINUTO", "0"))


class Limiter:
    def __init__(self, limit=LIMITE, clock=time.monotonic):
        self.limit = limit
        self.clock = clock
        self._minute = None
        self._count = Counter()
        self._lock = threading.Lock()

    def allow(self, ip):
        if self.limit <= 0:
            return True
        with self._lock:
            minute = int(self.clock() // 60)
            if minute != self._minute:  # minuto novo: zera tudo, então a memória também não cresce
                self._minute = minute
                self._count.clear()
            self._count[ip] += 1
            return self._count[ip] <= self.limit


def client_ip(request):
    """No Cloud Run, o Google põe o IP verdadeiro no fim do X-Forwarded-For (o começo pode ser inventado)."""
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[-1].strip() or (request.client.host if request.client else "?")
