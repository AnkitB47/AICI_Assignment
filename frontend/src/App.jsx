import { useState, useCallback } from 'react'
import './App.css'

// API base URL - use /api prefix for dev proxy, or direct URL
const API_BASE = import.meta.env.PROD ? '' : '/api'

// Sample objects for testing
const SAMPLE_OBJECTS = JSON.stringify([
    {
        "type": "POLYLINE",
        "layer": "Walls",
        "points": [[0, 0], [10, 0], [10, 8], [0, 8], [0, 0]]
    },
    {
        "type": "POLYLINE",
        "layer": "Plot Boundary",
        "points": [[-5, -5], [20, -5], [20, 15], [-5, 15], [-5, -5]]
    },
    {
        "type": "LINE",
        "layer": "Highway",
        "points": [[-10, -5], [30, -5]]
    }
], null, 2)

function App() {
    // Auth state
    const [token, setToken] = useState(localStorage.getItem('token') || '')
    const [username, setUsername] = useState(localStorage.getItem('username') || '')
    const [authUsername, setAuthUsername] = useState('')
    const [authPassword, setAuthPassword] = useState('')

    // Session state
    const [sessionId, setSessionId] = useState('')
    const [objectsJson, setObjectsJson] = useState(SAMPLE_OBJECTS)
    const [objectsCount, setObjectsCount] = useState(0)

    // Q&A state
    const [question, setQuestion] = useState('')
    const [answer, setAnswer] = useState(null)

    // UI state
    const [loading, setLoading] = useState(false)
    const [error, setError] = useState('')
    const [success, setSuccess] = useState('')

    const clearMessages = () => {
        setError('')
        setSuccess('')
    }

    const apiCall = useCallback(async (endpoint, options = {}) => {
        const headers = {
            'Content-Type': 'application/json',
            ...options.headers
        }

        if (token) {
            headers['Authorization'] = `Bearer ${token}`
        }

        const response = await fetch(`${API_BASE}${endpoint}`, {
            ...options,
            headers
        })

        if (!response.ok) {
            const error = await response.json().catch(() => ({ detail: response.statusText }))
            throw new Error(error.detail || 'Request failed')
        }

        return response.json()
    }, [token])

    const handleRegister = async (e) => {
        e.preventDefault()
        clearMessages()
        setLoading(true)

        try {
            const data = await apiCall('/auth/register', {
                method: 'POST',
                body: JSON.stringify({ username: authUsername, password: authPassword })
            })

            setToken(data.access_token)
            setUsername(authUsername)
            localStorage.setItem('token', data.access_token)
            localStorage.setItem('username', authUsername)
            setSuccess('Registration successful!')
            setAuthPassword('')

            // Fetch session
            await fetchSession(data.access_token)
        } catch (err) {
            setError(err.message)
        } finally {
            setLoading(false)
        }
    }

    const handleLogin = async (e) => {
        e.preventDefault()
        clearMessages()
        setLoading(true)

        try {
            const data = await apiCall('/auth/login/json', {
                method: 'POST',
                body: JSON.stringify({ username: authUsername, password: authPassword })
            })

            setToken(data.access_token)
            setUsername(authUsername)
            localStorage.setItem('token', data.access_token)
            localStorage.setItem('username', authUsername)
            setSuccess('Login successful!')
            setAuthPassword('')

            // Fetch session
            await fetchSession(data.access_token)
        } catch (err) {
            setError(err.message)
        } finally {
            setLoading(false)
        }
    }

    const handleLogout = () => {
        setToken('')
        setUsername('')
        setSessionId('')
        setObjectsCount(0)
        setAnswer(null)
        localStorage.removeItem('token')
        localStorage.removeItem('username')
        setSuccess('Logged out')
    }

    const fetchSession = async (authToken) => {
        try {
            const data = await fetch(`${API_BASE}/session`, {
                headers: { 'Authorization': `Bearer ${authToken || token}` }
            }).then(r => r.json())

            setSessionId(data.session_id)
            setObjectsCount(data.objects_count)
        } catch (err) {
            console.error('Failed to fetch session:', err)
        }
    }

    const handleUpdateObjects = async () => {
        clearMessages()
        setLoading(true)

        try {
            // Validate JSON
            let parsed
            try {
                parsed = JSON.parse(objectsJson)
            } catch {
                throw new Error('Invalid JSON format. Please check your syntax.')
            }

            if (!Array.isArray(parsed)) {
                throw new Error('Objects must be a JSON array')
            }

            const data = await apiCall('/session/objects', {
                method: 'PUT',
                body: JSON.stringify({ objects: parsed })
            })

            setSessionId(data.session_id)
            setObjectsCount(data.objects_count)
            setSuccess(`Updated ${data.objects_count} objects`)
        } catch (err) {
            setError(err.message)
        } finally {
            setLoading(false)
        }
    }

    const handleAsk = async () => {
        if (!question.trim()) {
            setError('Please enter a question')
            return
        }

        clearMessages()
        setLoading(true)
        setAnswer(null)

        try {
            const data = await apiCall('/ask', {
                method: 'POST',
                body: JSON.stringify({ question })
            })

            setAnswer(data)
            setSessionId(data.session_id)
        } catch (err) {
            setError(err.message)
        } finally {
            setLoading(false)
        }
    }

    return (
        <div className="app">
            <header className="header">
                <h1>AICI Hybrid RAG Q&A</h1>
                <p>Conversational Q&A System with Document + Object Reasoning</p>
            </header>

            {/* Auth Section */}
            <section className="auth-section">
                {!token ? (
                    <form className="auth-form" onSubmit={handleLogin}>
                        <div className="form-group">
                            <label>Username</label>
                            <input
                                type="text"
                                value={authUsername}
                                onChange={(e) => setAuthUsername(e.target.value)}
                                placeholder="Enter username"
                                required
                                minLength={3}
                            />
                        </div>
                        <div className="form-group">
                            <label>Password</label>
                            <input
                                type="password"
                                value={authPassword}
                                onChange={(e) => setAuthPassword(e.target.value)}
                                placeholder="Enter password"
                                required
                                minLength={6}
                            />
                        </div>
                        <button type="submit" disabled={loading}>Login</button>
                        <button type="button" onClick={handleRegister} disabled={loading} className="secondary">
                            Register
                        </button>
                    </form>
                ) : (
                    <div className="user-info">
                        <span>Logged in as <span className="username">{username}</span></span>
                        <span>Session: {sessionId}</span>
                        <span>Objects: {objectsCount}</span>
                        <button onClick={handleLogout} className="secondary">Logout</button>
                    </div>
                )}
            </section>

            {/* Status Messages */}
            {error && <div className="status-message error">{error}</div>}
            {success && <div className="status-message success">{success}</div>}

            {token && (
                <>
                    <div className="main-section">
                        {/* Objects Panel */}
                        <div className="panel objects-panel">
                            <h2>Ephemeral Objects (JSON)</h2>
                            <textarea
                                value={objectsJson}
                                onChange={(e) => setObjectsJson(e.target.value)}
                                placeholder="Paste your JSON objects array here..."
                            />
                            <div className="button-row" style={{ marginTop: '1rem' }}>
                                <button onClick={handleUpdateObjects} disabled={loading} className="success">
                                    Update Objects
                                </button>
                            </div>
                        </div>

                        {/* Question Panel */}
                        <div className="panel">
                            <h2>Ask a Question</h2>
                            <div className="question-section">
                                <textarea
                                    value={question}
                                    onChange={(e) => setQuestion(e.target.value)}
                                    placeholder="Enter your question about the documents or objects..."
                                />
                                <div className="button-row">
                                    <button onClick={handleAsk} disabled={loading || !question.trim()}>
                                        {loading ? <span className="loading">Thinking</span> : 'Ask'}
                                    </button>
                                </div>
                            </div>
                        </div>

                        {/* Answer Panel */}
                        {answer && (
                            <div className="panel answer-panel">
                                <h2>Answer</h2>
                                <div className="answer-content">{answer.answer}</div>

                                {/* Warnings */}
                                {answer.warnings?.length > 0 && (
                                    <div className="warnings">
                                        {answer.warnings.map((w, i) => (
                                            <div key={i} className="warning-item">⚠️ {w}</div>
                                        ))}
                                    </div>
                                )}

                                {/* Document Evidence */}
                                {answer.doc_evidence?.length > 0 && (
                                    <div className="evidence-section">
                                        <h3>📄 Document Evidence</h3>
                                        <div className="evidence-list">
                                            {answer.doc_evidence.map((e, i) => (
                                                <div key={i} className="evidence-item">
                                                    <strong>{e.section_title}</strong>: {e.snippet}
                                                </div>
                                            ))}
                                        </div>
                                    </div>
                                )}

                                {/* Object Evidence */}
                                {answer.object_evidence?.length > 0 && (
                                    <div className="evidence-section">
                                        <h3>🔷 Object Evidence</h3>
                                        <div className="evidence-list">
                                            {answer.object_evidence.map((e, i) => (
                                                <div key={i} className="evidence-item object">{e.fact}</div>
                                            ))}
                                        </div>
                                    </div>
                                )}

                                {/* Assumptions */}
                                {answer.assumptions?.length > 0 && (
                                    <div className="evidence-section">
                                        <h3>💡 Assumptions</h3>
                                        <div className="evidence-list">
                                            {answer.assumptions.map((a, i) => (
                                                <div key={i} className="evidence-item">{a}</div>
                                            ))}
                                        </div>
                                    </div>
                                )}

                                {/* Debug Panel */}
                                <details className="debug-panel">
                                    <summary>Debug Info</summary>
                                    <div className="debug-content">
                                        <pre>{JSON.stringify(answer.debug, null, 2)}</pre>
                                    </div>
                                </details>
                            </div>
                        )}
                    </div>
                </>
            )}
        </div>
    )
}

export default App
