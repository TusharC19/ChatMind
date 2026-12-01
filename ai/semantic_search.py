import re
import socket
import numpy as np
import pandas as pd

try:
    import faiss
except Exception:
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None


MODEL_NAME = "all-MiniLM-L6-v2"

# Process-level model singleton to prevent redundant multi-second reloads
_MODEL_CACHE = {}


def _is_network_available():
    """Fast check to see if outbound network is available (0.5s timeout)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.5)
        s.connect(("8.8.8.8", 53))
        s.close()
        return True
    except Exception:
        return False


def get_shared_encoder(model_name=MODEL_NAME):
    """Retrieve cached SentenceTransformer model instance with resilient, instant fallback."""
    if model_name not in _MODEL_CACHE:
        if SentenceTransformer is not None:
            # 1. Try local cache first for instant offline loading
            try:
                _MODEL_CACHE[model_name] = SentenceTransformer(
                    model_name,
                    local_files_only=True
                )
                return _MODEL_CACHE[model_name]
            except Exception:
                pass

            # 2. Check network before attempting online download to avoid long retry hangs
            if _is_network_available():
                try:
                    _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
                    return _MODEL_CACHE[model_name]
                except Exception as e:
                    print(f"Notice: Could not download SentenceTransformer: {e}")

            _MODEL_CACHE[model_name] = None
        else:
            _MODEL_CACHE[model_name] = None
    return _MODEL_CACHE[model_name]


class SemanticSearch:

    def __init__(self, window=2):
        self.model = get_shared_encoder(MODEL_NAME)
        self.window = window
        self.index = None
        self.messages = None
        self.ai_results = None

        self.searchable_indices = []
        self.searchable_texts = []

    def is_indexed(self):
        """Check if index has been built and is ready for queries."""
        if self.model is not None and self.index is not None:
            return self.index.ntotal > 0
        return len(self.searchable_texts) > 0

    def _is_searchable(self, message):
        """
        Decide whether an individual message contains
        enough information to be useful for search.
        """
        if not isinstance(message, str):
            return False

        message = message.strip()

        if not message:
            return False

        noise_messages = {
            "<media omitted>",
            "you deleted this message",
            "this message was deleted",
            "this message was edited",
        }

        if message.lower() in noise_messages:
            return False

        # Ignore single-word confirmations and pure noise
        if len(message.split()) < 2:
            return False

        return True

    def _normalize_text(self, text):
        """Normalize text for keyword matching."""
        text = str(text).lower()

        text = re.sub(
            r"https?://\S+|www\.\S+",
            " ",
            text
        )

        text = re.sub(
            r"[^a-z0-9\s]",
            " ",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    def _get_keywords(self, text):
        """Extract useful keywords from text."""
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were",
            "do", "did", "does", "what", "when", "where",
            "who", "how", "why", "which", "about", "with",
            "for", "from", "to", "of", "in", "on", "and",
            "or", "me", "we", "i", "you", "my", "our",
            "it", "need", "this", "that", "these", "those"
        }

        words = self._normalize_text(text).split()

        return [
            word
            for word in words
            if word not in stop_words
            and len(word) >= 2
        ]

    def _keyword_score(self, query, message):
        """Calculate keyword overlap ratio between query and message."""
        query_keywords = set(self._get_keywords(query))

        if not query_keywords:
            return 0.0

        message_keywords = set(self._get_keywords(message))

        if not message_keywords:
            return 0.0

        matches = query_keywords & message_keywords
        return len(matches) / len(query_keywords)

    def build_index(self, df, ai_results=None, batch_size=64):
        """
        Build the semantic vector search index using FAISS (or keyword index fallback).
        ai_results is optional and will enrich results when available.
        """
        self.messages = df.reset_index(drop=True).copy()

        if ai_results is not None:
            self.ai_results = ai_results.copy()
        else:
            self.ai_results = None

        self.searchable_indices = []
        self.searchable_texts = []

        for index, row in self.messages.iterrows():
            message = str(row["message"]).strip()

            if not self._is_searchable(message):
                continue

            self.searchable_indices.append(index)
            self.searchable_texts.append(message)

        if not self.searchable_texts:
            raise ValueError(
                "No searchable messages were found in this chat."
            )

        # If embedding model and FAISS are available, build vector index
        if self.model is not None and faiss is not None:
            embeddings = self.model.encode(
                self.searchable_texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=False
            )

            embeddings = embeddings.astype("float32")
            faiss.normalize_L2(embeddings)

            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)
            self.index.add(embeddings)
        else:
            self.index = None

    def attach_ai_results(self, ai_results):
        """Update or attach validated AI results without rebuilding the vector index."""
        if ai_results is not None:
            self.ai_results = ai_results.copy()
        else:
            self.ai_results = None

    def _get_context(self, index):
        """Retrieve original conversation surrounding a matched message."""
        start = max(0, index - self.window)
        end = min(len(self.messages), index + self.window + 1)

        context = []

        for i in range(start, end):
            row = self.messages.iloc[i]
            context.append({
                "message_id": int(row["message_id"]),
                "date": str(row["date"]),
                "user": str(row["user"]),
                "message": str(row["message"])
            })

        return context

    def _matches_constraints(self, row, participant=None, date_from=None, date_to=None):
        """Check optional participant and date range constraints against a message row."""
        if participant and str(participant).strip() not in {"", "Overall"}:
            if str(row.get("user", "")).strip().lower() != str(participant).strip().lower():
                return False

        if date_from is not None or date_to is not None:
            msg_dt = pd.to_datetime(row.get("date"), errors="coerce")
            if pd.isna(msg_dt):
                return False
            msg_date = msg_dt.date()
            if date_from is not None:
                from_dt = pd.to_datetime(date_from, errors="coerce")
                if pd.notna(from_dt) and msg_date < from_dt.date():
                    return False
            if date_to is not None:
                to_dt = pd.to_datetime(date_to, errors="coerce")
                if pd.notna(to_dt) and msg_date > to_dt.date():
                    return False

        return True

    def get_message_with_context(self, message_id):
        """Fetch a specific message and its surrounding window by message_id."""
        if self.messages is None or self.messages.empty:
            return None
        matches = self.messages.index[
            self.messages["message_id"].astype(int) == int(message_id)
        ].tolist()
        if not matches:
            return None
        idx = matches[0]
        row = self.messages.iloc[idx]
        return {
            "message_id": int(row["message_id"]),
            "date": str(row["date"]),
            "user": str(row["user"]),
            "message": str(row["message"]),
            "context": self._get_context(idx),
            "ai_result": self._find_ai_result(int(row["message_id"])),
        }

    def _find_ai_result(self, message_id):
        """Find AI-extracted metadata associated with a message ID."""
        if self.ai_results is None or self.ai_results.empty:
            return None

        matches = self.ai_results[
            self.ai_results["message_id"] == message_id
        ]

        if matches.empty:
            return None

        row = matches.iloc[0]

        return {
            "type": row.get("type"),
            "task": row.get("task"),
            "requested_by": row.get("requested_by"),
            "assigned_to": row.get("assigned_to"),
            "is_commitment": row.get("is_commitment"),
            "deadline": row.get("deadline"),
            "deadline_text": row.get("deadline_text") or row.get("deadline"),
            "normalized_deadline": row.get("normalized_deadline"),
            "status": row.get("status"),
            "priority": row.get("priority"),
            "confidence": row.get("confidence"),
            "evidence": row.get("evidence"),
            "is_important": row.get("is_important"),
        }

    def _ai_relevance_score(self, query, ai_result):
        """Estimate how relevant an AI-extracted result is to the user's query."""
        if ai_result is None:
            return 0.0

        searchable_parts = []

        for field in [
            "type", "task", "requested_by", "assigned_to",
            "deadline", "deadline_text", "normalized_deadline", "status", "evidence"
        ]:
            value = ai_result.get(field)
            if value is not None and not pd.isna(value):
                searchable_parts.append(str(value))

        if not searchable_parts:
            return 0.0

        ai_text = " ".join(searchable_parts)
        return self._keyword_score(query, ai_text)

    def search(self, query, top_k=5, participant=None, date_from=None, date_to=None):
        """
        Hybrid search using:
        1. Semantic embedding similarity (when available)
        2. Keyword overlap (message + participant)
        3. AI-extracted information (when available)

        Supports optional participant and date range constraints.
        """
        if not self.is_indexed():
            raise RuntimeError("Search index has not been built yet.")

        if not isinstance(query, str) or not query.strip():
            return []

        ranked_results = []
        has_ai = self.ai_results is not None and not self.ai_results.empty
        has_constraints = (
            (participant and str(participant).strip() not in {"", "Overall"})
            or date_from is not None
            or date_to is not None
        )

        # Vector search mode
        if self.model is not None and self.index is not None and faiss is not None:
            # Expand candidate pool when participant/date constraints are active
            # so matching messages inside the constrained slice aren't missed.
            candidate_k = (
                len(self.searchable_indices)
                if has_constraints
                else min(max(top_k * 4, 20), len(self.searchable_indices))
            )

            query_embedding = self.model.encode(
                [query],
                convert_to_numpy=True
            ).astype("float32")

            faiss.normalize_L2(query_embedding)

            semantic_scores, indices = self.index.search(
                query_embedding,
                candidate_k
            )

            for semantic_score, vector_index in zip(
                semantic_scores[0],
                indices[0]
            ):
                if vector_index == -1:
                    continue

                original_index = self.searchable_indices[vector_index]
                row = self.messages.iloc[original_index]

                if not self._matches_constraints(
                    row,
                    participant=participant,
                    date_from=date_from,
                    date_to=date_to,
                ):
                    continue

                message = self.searchable_texts[vector_index]
                keyword_score = self._keyword_score(query, f"{row['user']} {message}")
                message_id = int(row["message_id"])

                ai_result = self._find_ai_result(message_id)
                ai_score = self._ai_relevance_score(query, ai_result) if has_ai else 0.0

                if has_ai:
                    combined_score = (
                        0.55 * float(semantic_score)
                        + 0.25 * float(keyword_score)
                        + 0.20 * float(ai_score)
                    )
                else:
                    combined_score = (
                        0.70 * float(semantic_score)
                        + 0.30 * float(keyword_score)
                    )

                relevance_pct = round(
                    float(np.clip(combined_score, 0.0, 1.0)) * 100,
                    1
                )

                ranked_results.append({
                    "message_id": message_id,
                    "date": str(row["date"]),
                    "user": str(row["user"]),
                    "message": str(row["message"]),
                    "semantic_score": float(semantic_score),
                    "keyword_score": float(keyword_score),
                    "ai_score": float(ai_score),
                    "score": combined_score,
                    "relevance_percent": relevance_pct,
                    "context": self._get_context(original_index),
                    "ai_result": ai_result,
                })
        else:
            # High-performance keyword & lexical scoring fallback
            for idx, message in zip(self.searchable_indices, self.searchable_texts):
                row = self.messages.iloc[idx]

                if not self._matches_constraints(
                    row,
                    participant=participant,
                    date_from=date_from,
                    date_to=date_to,
                ):
                    continue

                message_id = int(row["message_id"])

                keyword_score = self._keyword_score(query, f"{row['user']} {message}")
                ai_result = self._find_ai_result(message_id)
                ai_score = self._ai_relevance_score(query, ai_result) if has_ai else 0.0

                combined_score = (
                    0.65 * float(keyword_score)
                    + 0.35 * float(ai_score)
                )

                if combined_score > 0.05:
                    relevance_pct = round(float(np.clip(combined_score, 0.0, 1.0)) * 100, 1)
                    ranked_results.append({
                        "message_id": message_id,
                        "date": str(row["date"]),
                        "user": str(row["user"]),
                        "message": str(row["message"]),
                        "semantic_score": float(keyword_score),
                        "keyword_score": float(keyword_score),
                        "ai_score": float(ai_score),
                        "score": combined_score,
                        "relevance_percent": relevance_pct,
                        "context": self._get_context(idx),
                        "ai_result": ai_result,
                    })

        ranked_results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked_results[:top_k]
