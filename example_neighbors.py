"""Учебный пример user-based рекомендаций. Запуск: python example_neighbors.py"""

# Исходные данные: множество купленных товаров для каждого пользователя.
purchases = {
    "Ты": {"Палатка", "Спальник"},
    "Аня": {"Палатка", "Спальник", "Коврик"},
    "Борис": {"Кофемашина", "Кофе"},
    "Вера": {"Палатка", "Коврик", "Рюкзак"},
}


def jaccard(first, second):
    """Сходство Жаккара: общие товары / все разные товары."""
    common = first & second  # Пересечение множеств.
    all_items = first | second  # Объединение множеств.
    return len(common) / len(all_items) if all_items else 0.0


def recommend(user, limit=10):
    known_items = purchases[user]
    scores = {}

    for neighbor, neighbor_items in purchases.items():
        if neighbor == user:
            continue

        similarity = jaccard(known_items, neighbor_items)
        print(f"Сходство с {neighbor}: {similarity:.3f}")
        if similarity == 0:
            continue

        # Уже купленные товары не рекомендуем.
        for item in sorted(neighbor_items - known_items):
            # Каждый сосед добавляет своё сходство к оценке товара.
            scores[item] = scores.get(item, 0.0) + similarity

    # При равных оценках сортируем по названию для воспроизводимости.
    ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return ranked[:limit]


if __name__ == "__main__":
    user = "Ты"
    print(f"Покупки пользователя «{user}»: {', '.join(sorted(purchases[user]))}\n")
    recommendations = recommend(user)
    print("\nРекомендации:")
    for position, (item, score) in enumerate(recommendations, start=1):
        print(f"{position}. {item}: {score:.3f}")
