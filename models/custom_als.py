"""Пятая модель: тот же решатель ALS, но содержательно другой target, не confidence."""
from models.ials import ImplicitALS


class FunnelALS(ImplicitALS):
    def fit(self, binary, counts=None, custom_targets=None, **kwargs):
        if custom_targets is None:
            raise ValueError("FunnelALS требует graded target по просмотрам/корзинам/покупкам")
        return super().fit(binary, counts=counts, targets=custom_targets)
