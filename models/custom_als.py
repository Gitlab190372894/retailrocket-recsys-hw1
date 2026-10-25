"""Пятая модель: тот же решатель ALS, но содержательно другой target, не confidence."""
from models.ials import ImplicitALS


class PlaytimeALS(ImplicitALS):
    def fit(self, binary, counts=None, custom_targets=None, **kwargs):
        if custom_targets is None:
            raise ValueError("PlaytimeALS требует graded target по времени игры")
        return super().fit(binary, counts=counts, targets=custom_targets)
