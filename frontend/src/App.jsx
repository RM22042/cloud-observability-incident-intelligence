
import { useState } from "react";
import "./App.css";

function App() {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);

  const handleSend = async () => {
    if (!question.trim()) return;

    const userQuestion = question;

    setMessages((previous) => [
      ...previous,
      { text: userQuestion, sender: "user" }
    ]);

    setQuestion("");

    try {
      const response = await fetch("http://127.0.0.1:8000/ask", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          question: userQuestion
        })
      });

      if (!response.ok) {
        throw new Error("Failed to get AI response");
      }

      const data = await response.json();

      setMessages((previous) => [
        ...previous,
        { text: data.answer, sender: "ai" }
      ]);

    } catch (error) {
      setMessages((previous) => [
        ...previous,
        {
          text: "Unable to connect to the AI backend. Please try again.",
          sender: "ai"
        }
      ]);

      console.error(error);
    }
  };
  return (
    <div className="app-container">

      <aside className="sidebar">
        <h2>Cloud Intelligence</h2>

        <button className="new-chat">
          + New Conversation
        </button>

        <div className="sidebar-info">
          <p>INCIDENT INTELLIGENCE</p>
          <span>AI-powered incident analysis</span>
        </div>

        <div className="sidebar-footer">
          Cloud Observability Platform
        </div>
      </aside>

      <main className="chat-section">

        <header className="chat-header">
          <div>
            <h2>Incident Intelligence Assistant</h2>
            <p>Investigate cloud incidents using AI</p>
          </div>

          <span className="status">● System Ready</span>
        </header>

        <div className="chat-content">

          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">✦</div>

              <h1>How can I help you?</h1>

              <p>
                Ask questions about cloud incidents,
                historical patterns and unusual behaviour.
              </p>

              <div className="suggestions">
                <button onClick={() =>
                  setQuestion("Why did the ecommerce API show unusual behaviour?")
                }>
                  Why did the ecommerce API show unusual behaviour?
                </button>

                <button onClick={() =>
                  setQuestion("Which services were affected by the latest incident?")
                }>
                  Which services were affected?
                </button>

                <button onClick={() =>
                  setQuestion("Compare the current incident with historical incidents.")
                }>
                  Compare with historical incidents
                </button>
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((message, index) => (
                <div
                  key={index}
                  className={`message ${message.sender}`}
                >
                  {message.text}
                </div>
              ))}
            </div>
          )}

        </div>

        <div className="input-area">
          <div className="input-box">
            <input
              type="text"
              placeholder="Ask anything about an incident..."
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) =>
                event.key === "Enter" && handleSend()
              }
            />

            <button onClick={handleSend}>
              Send ↑
            </button>
          </div>

          <p>
            AI-generated responses should be verified against
            incident evidence.
          </p>
        </div>

      </main>
    </div>
  );
}

export default App;
