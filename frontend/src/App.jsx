import { useEffect, useRef, useState } from 'react'
import './App.css'

// In dev, Vite proxies /ask to Flask on :5000 (see vite.config.js).
// For a deployed build, set VITE_API_URL to the backend's /ask URL.
const API_URL = import.meta.env.VITE_API_URL ?? '/ask'

const WELCOME = {
  id: 0,
  role: 'assistant',
  content:
    'Hi! I can explain investing concepts, run financial calculations, ' +
    'or summarise the latest market news.\n\nTry one of the suggestions below, or ask your own question.',
}

// One example prompt per capability (teaching, each calculator, each news
// tool) plus a multi-step one that exercises chained tool calls.
const SUGGESTIONS = [
  // Teaching
  'Explain diversification in simple terms',
  // Calculators
  'Calculate compound interest on $10,000 at 7% for 10 years',
  'What is the ROI if I invested $2,500 and now have $4,000 over 4 years?',
  'How should I allocate $50,000 with a moderate risk profile?',
  'Project my retirement: age 30, retire at 65, $10,000 saved, $500 per month, 7% return',
  'Compare an investment returning 8.5% with 12% risk vs one returning 10% with 20% risk',
  // News / market data
  "What's the latest stock market news today?",
  'Show me the current market summary for the major indices',
  "What's the current price and P/E ratio for AAPL?",
  // Multi-step (calculator + news in one question)
  'Calculate compound interest on $10,000 at 7% for 10 years and check the latest market news',
]

// Inline markdown (**bold**, *italic*, `code`) -> React nodes.
// Deliberately small: full Markdown would collapse the backend calculator's
// plain-text line breaks/alignment into flowing paragraphs.
function renderInline(text, keyPrefix) {
  const nodes = []
  const pattern = /\*\*([^*]+)\*\*|\*([^*]+)\*|`([^`]+)`/g
  let lastIndex = 0
  let match
  let i = 0
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index))
    }
    if (match[1] !== undefined) {
      nodes.push(<strong key={`${keyPrefix}-b${i++}`}>{match[1]}</strong>)
    } else if (match[2] !== undefined) {
      nodes.push(<em key={`${keyPrefix}-i${i++}`}>{match[2]}</em>)
    } else {
      nodes.push(<code key={`${keyPrefix}-c${i++}`}>{match[3]}</code>)
    }
    lastIndex = pattern.lastIndex
  }
  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex))
  }
  return nodes
}

function AssistantContent({ content }) {
  return content.split('\n').map((line, index) => {
    const heading = line.match(/^#{1,6}\s+(.*)$/)
    if (heading) {
      return (
        <div key={index} className="md-heading">
          {renderInline(heading[1], `h${index}`)}
        </div>
      )
    }
    const bullet = line.match(/^\s*[*\-]\s+(.*)$/)
    const text = bullet ? `• ${bullet[1]}` : line
    return (
      <div key={index}>
        {renderInline(text, `l${index}`)}
        {text === '' ? ' ' : null}
      </div>
    )
  })
}

export default function App() {
  const [messages, setMessages] = useState([WELCOME])
  // Suggestions the user has already chosen: they stop being offered.
  const [usedSuggestions, setUsedSuggestions] = useState([])
  // Whether the example-prompt row is visible (the X dismisses it; Clear chat
  // brings it back, same as chosen suggestions).
  const [showSuggestions, setShowSuggestions] = useState(true)
  const [input, setInput] = useState('')
  const [isSending, setIsSending] = useState(false)
  const messagesRef = useRef(null)
  const idRef = useRef(1)

  // Keep the newest message in view.
  useEffect(() => {
    const el = messagesRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [messages, isSending])

  async function sendMessage(text) {
    const query = text.trim()
    if (!query || isSending) return

    const userMessage = { id: idRef.current++, role: 'user', content: query }
    setMessages((prev) => [...prev, userMessage])
    setInput('')
    setIsSending(true)

    try {
      const res = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.error || `Request failed (${res.status})`)
      }
      const reply =
        typeof data.response === 'string' && data.response.trim()
          ? data.response
          : 'The assistant returned an empty response. Please try again.'
      const steps = Array.isArray(data.steps) ? data.steps : []
      setMessages((prev) => [
        ...prev,
        { id: idRef.current++, role: 'assistant', content: reply, steps },
      ])
    } catch (err) {
      const isNetworkError = err instanceof TypeError
      setMessages((prev) => [
        ...prev,
        {
          id: idRef.current++,
          role: 'assistant',
          content: isNetworkError
            ? `Could not reach the backend at ${API_URL}. ` +
              'Check that VITE_API_URL points to your deployed backend ' +
              '(with /ask), or that the local backend is running ' +
              '(`python app.py` on port 5000), then try again.'
            : `Error: ${err.message}`,
        },
      ])
    } finally {
      setIsSending(false)
    }
  }

  function handleSubmit(event) {
    event.preventDefault()
    sendMessage(input)
  }

  function handleClear() {
    if (isSending) return
    setMessages([WELCOME])
    setUsedSuggestions([])
    setShowSuggestions(true)
    setInput('')
  }

  const visibleSuggestions = SUGGESTIONS.filter(
    (suggestion) => !usedSuggestions.includes(suggestion),
  )

  return (
    <div className="app">
      <header className="header">
        <h1>💰 Financial AI Assistant</h1>
        <button
          type="button"
          className="clear-btn"
          onClick={handleClear}
          disabled={isSending}
        >
          Clear chat
        </button>
      </header>

      <main className="chatbox" ref={messagesRef} aria-live="polite">
        {messages.map((message) => (
          <div key={message.id} className={`message ${message.role}`}>
            {message.role === 'assistant' ? (
              <>
                <AssistantContent content={message.content} />
                {message.steps?.length > 0 && (
                  <div className="tool-steps">
                    <div className="tool-steps-title">What I did</div>
                    <ul>
                      {message.steps.map((step, index) => (
                        <li key={index}>{step}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </>
            ) : (
              message.content
            )}
          </div>
        ))}
        {isSending && (
          <div className="message assistant thinking" aria-label="Assistant is thinking">
            <span className="dot" />
            <span className="dot" />
            <span className="dot" />
          </div>
        )}
      </main>

      {/* Hide the suggestions while a response is loading; they return
          as soon as the full response has arrived. A suggestion that was
          chosen is removed for good (until the chat is cleared). */}
      {!isSending && showSuggestions && visibleSuggestions.length > 0 && (
        <div className="suggestions-wrap">
          <button
            type="button"
            className="suggestions-close"
            onClick={() => setShowSuggestions(false)}
            aria-label="Hide example prompts"
            title="Hide example prompts"
          >
            ×
          </button>
          <div className="suggestions">
            {visibleSuggestions.map((suggestion) => (
              <button
                key={suggestion}
                type="button"
                className="chip"
                onClick={() => {
                  setUsedSuggestions((prev) =>
                    prev.includes(suggestion) ? prev : [...prev, suggestion],
                  )
                  sendMessage(suggestion)
                }}
              >
                {suggestion}
              </button>
            ))}
          </div>
        </div>
      )}

      <form className="composer" onSubmit={handleSubmit}>
        <input
          type="text"
          value={input}
          onChange={(event) => setInput(event.target.value)}
          placeholder="Ask about investing, markets, or finance…"
          aria-label="Ask about investing, markets, or finance"
          autoFocus
        />
        <button type="submit" disabled={isSending || !input.trim()}>
          Send
        </button>
      </form>

      <p className="footer-note">
        Educational information only, not financial advice.
      </p>
    </div>
  )
}
