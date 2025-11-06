from flask import Flask, request, jsonify
from ..domain.types import QAQuery
from ..repositories.index_repo import FaissIndexRepository
from ..services.messi_service import MessiService

def create_app():
    app = Flask(__name__)

    repo = FaissIndexRepository()
    service = MessiService(repo=repo, llm=None)

    # Testlerde kolay override için: app.messi_service referansı
    app.messi_service = service

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/ask")
    def ask():
        data = request.get_json(force=True) or {}
        question = (data.get("question") or "").strip()
        if not question:
            return jsonify({"error": "question is required"}), 400

        top_k = int(data.get("top_k", 5))
        q = QAQuery(question=question)

        # Testlerde FakeRepo ile enjekte edilebilsin diye app üzerindeki servisi kullan
        svc = getattr(app, "messi_service", service)
        result = svc.answer(q, top_k=top_k)
        return jsonify(result.model_dump())

    # --- Global error handler: JSON hata dönsün ---
    @app.errorhandler(Exception)
    def handle_err(e):
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

    return app

if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=8000, debug=False, use_reloader=False)
