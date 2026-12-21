import os

from flask_cors import CORS
from flask import Flask, request, jsonify
from Financial_Advisor import SimpleFinancialAgent, GOOGLE_API_KEY

app = Flask(__name__)
CORS(app)
agent = SimpleFinancialAgent(GOOGLE_API_KEY)

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    query = data.get("query", "")
#    if not query:
#        return jsonify({"error": "No query provided"}), 400
    try:
        response = agent.process_query(query)
#        response.headers['Access-Control-Allow-Origin', '*']
#        print(response) 
        return jsonify({"response": response})
#        response = flask.Response('hello world')
#        response.headers['Access-Control-Allow-Origin'] = '*'
#        return response
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Local dev: python app.py  (PORT env overrides the 5000 default;
    # set FLASK_DEBUG=1 for the debugger/reloader, never in production.
    # Hosted platforms use gunicorn instead: gunicorn app:app)
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true", "yes")
    app.run(host="0.0.0.0", port=port, debug=debug)
