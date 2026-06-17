from flask import Flask, render_template, request, jsonify
from pgpi_core import run_inference, init_graph

app = Flask(__name__)

# Preload graph on startup so the first request isn't slow
print("Preloading Facebook Graph...")
init_graph()
print("Graph loaded successfully!")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/infer", methods=["POST"])
def infer():
    data = request.get_json()
    if not data or "user_id" not in data:
        return jsonify({"error": "Missing user_id"}), 400
        
    try:
        result = run_inference(data["user_id"])
        return jsonify(result)
    except Exception as e:
        import traceback
        return jsonify({
            "success": False,
            "error": str(e),
            "trace": traceback.format_exc()
        }), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
