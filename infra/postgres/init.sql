-- Выполняется один раз при первом старте контейнера postgres (пустой том pgdata).
-- litellm — служебная БД шлюза (ключи, бюджеты, учёт расходов); assistant — БД приложения.
CREATE DATABASE litellm;
CREATE DATABASE assistant;

\c assistant
CREATE EXTENSION IF NOT EXISTS vector;
