import React, { useState, useRef } from 'react'

const API = '/api'

// ── Helpers ────────────────────────────────────────────────

const getVerdictClass = (v) => {
  if (!v) return ''
  if (v === 'FAKE') return 'fake'
  if (v === 'SUSPICIOUS') return 'suspicious'
  return 'real'
}

const getVerdictIcon = (v) => {
  if (v === 'FAKE') return '🚨'
  if (v === 'SUSPICIOUS') return '⚠️'
  return '✅'
}

const getScoreClass = (score, invert = false) => {
  const s = invert ? 100 - score : score
  if (s >= 70) return 'danger'
  if (s >= 40) return 'warning'
  return 'success'
}

// ── Confidence Gauge ────────────────────────────────────────

function ConfidenceGauge({ confidence, verdictClass }) {
  const r = 42
  const circ = 2 * Math.PI * r
  const filled = (confidence / 100) * circ
  return (
    <div className="gauge-wrapper">
      <svg width="110" height="110" viewBox="0 0 110 110" className="gauge-svg">
        <circle cx="55" cy="55" r={r} className="gauge-track" />
        <circle
          cx="55" cy="55" r={r}
          className="gauge-fill"
          strokeDasharray={`${filled} ${circ}`}
        />
        <text x="55" y="51" textAnchor="middle" className="gauge-num" style={{fontSize:26,fontFamily:'Space Grotesk, sans-serif',fill:'var(--text-primary)',fontWeight:700,transform:'rotate(90deg)',transformOrigin:'55px 55px'}}>
          {confidence}%
        </text>
        <text x="55" y="66" textAnchor="middle" className="gauge-label" style={{fontSize:9,fontFamily:'JetBrains Mono, monospace',fill:'var(--text-muted)',transform:'rotate(90deg)',transformOrigin:'55px 55px'}}>
          CONFIDENCE
        </text>
      </svg>
    </div>
  )
}

// ── Score Card ──────────────────────────────────────────────

function ScoreCard({ label, value, description, colorClass }) {
  return (
    <div className={`score-card ${colorClass}`}>
      <div className="score-card-label">{label}</div>
      <div className="score-value-row">
        <span className="score-value">{value}</span>
        <span className="score-unit">/ 100</span>
      </div>
      <div className="score-bar-track">
        <div className="score-bar-fill" style={{ width: `${value}%` }} />
      </div>
      {description && <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 8 }}>{description}</div>}
    </div>
  )
}

// ── Red Flag Item ───────────────────────────────────────────

function FlagItem({ flag, index }) {
  return (
    <div className={`flag-item ${flag.severity}`} style={{ animationDelay: `${index * 0.08}s` }}>
      <div className="flag-header">
        <span className="flag-name">{flag.name}</span>
        <span className={`flag-badge ${flag.severity}`}>{flag.severity}</span>
      </div>
      <div className="flag-desc">{flag.description}</div>
      {flag.excerpt && <div className="flag-excerpt">"{flag.excerpt}"</div>}
    </div>
  )
}

// ── Results Dashboard ───────────────────────────────────────

function ResultsDashboard({ result, imageInfo }) {
  const vc = getVerdictClass(result.verdict)
  const { scores = {}, red_flags = [], positive_signals = [], text_quality = {} } = result

  return (
    <div className="results-section">
      {/* Image info strip */}
      {imageInfo && (
        <div className="ocr-section">
          <div className="ocr-title">📸 Image Analysis
            {imageInfo.image_info && (
              <span style={{ color: 'var(--text-muted)', fontSize: 11, fontFamily: 'JetBrains Mono, monospace', marginLeft: 8 }}>
                {imageInfo.image_info.width}×{imageInfo.image_info.height}px · {imageInfo.image_info.file_size_kb}KB
              </span>
            )}
          </div>
          {imageInfo.ocr_available && imageInfo.extracted_text ? (
            <>
              <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 8 }}>Extracted text via OCR:</div>
              <div className="ocr-text">{imageInfo.extracted_text}</div>
            </>
          ) : (
            <div className="ocr-warning">
              <span>⚠️</span>
              <div>
                <strong>Tesseract OCR not available.</strong>
                <div style={{ marginTop: 6, whiteSpace: 'pre-line', fontSize: 12, color: 'var(--amber)' }}>
                  {imageInfo.ocr_error || 'Install Tesseract to enable image text extraction.'}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Verdict Banner */}
      <div className={`verdict-banner ${vc}`}>
        <div className="verdict-icon">{getVerdictIcon(result.verdict)}</div>
        <div className="verdict-text">
          <div className="verdict-label">Detection Result</div>
          <div className="verdict-value">{result.verdict}</div>
          <div className="verdict-summary">{result.summary}</div>
        </div>
        <ConfidenceGauge confidence={result.confidence} verdictClass={vc} />
      </div>

      {/* Score cards */}
      <div className="score-grid">
        <ScoreCard
          label="ML MODEL SCORE"
          value={scores.ml ?? 0}
          description="Random Forest classifier probability"
          colorClass={getScoreClass(scores.ml)}
        />
        <ScoreCard
          label="RED FLAG SCORE"
          value={scores.rules ?? 0}
          description="Rule-based heuristic detection"
          colorClass={getScoreClass(scores.rules)}
        />
        <ScoreCard
          label="TEXT QUALITY"
          value={scores.text_quality ?? 0}
          description="Grammar, professionalism, structure"
          colorClass={getScoreClass(scores.text_quality, true)}
        />
      </div>

      {/* Red flags + positive signals */}
      <div className="detail-grid">
        <div className="detail-card">
          <div className="detail-card-title">
            🚩 Red Flags Detected
            <span style={{ marginLeft: 'auto', fontFamily: 'JetBrains Mono, monospace', fontSize: 11, color: 'var(--text-muted)' }}>
              {red_flags.length} found
            </span>
          </div>
          {red_flags.length > 0 ? (
            <div className="flag-list">
              {red_flags.map((f, i) => <FlagItem key={f.id} flag={f} index={i} />)}
            </div>
          ) : (
            <div className="empty-state">
              <div className="empty-icon">✅</div>
              No red flags detected
            </div>
          )}
        </div>

        <div className="detail-card">
          <div className="detail-card-title">
            ✅ Trust Signals
            <span style={{ marginLeft: 'auto', fontFamily: 'JetBrains Mono, monospace', fontSize: 11, color: 'var(--text-muted)' }}>
              {positive_signals.length} found
            </span>
          </div>
          {positive_signals.length > 0 ? (
            <div className="signal-list">
              {positive_signals.map(s => (
                <div key={s.id} className="signal-item">
                  <span className="signal-check">✓</span>
                  {s.name}
                </div>
              ))}
            </div>
          ) : (
            <div className="empty-state">
              <div className="empty-icon">⚠️</div>
              No positive signals found
            </div>
          )}

          {text_quality?.issues?.length > 0 && (
            <div style={{ marginTop: 20 }}>
              <div className="detail-card-title" style={{ marginBottom: 10 }}>📝 Writing Issues</div>
              <div className="quality-issues">
                {text_quality.issues.map((issue, i) => (
                  <span key={i} className="quality-tag">{issue}</span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {!result.model_loaded && (
        <div style={{
          background: 'var(--amber-glow)',
          border: '1px solid rgba(245,158,11,0.25)',
          borderRadius: 'var(--radius-md)',
          padding: '14px 18px',
          fontSize: 13,
          color: 'var(--amber)',
          display: 'flex', gap: 10, alignItems: 'center'
        }}>
          ⚠️ <span>ML model not loaded — running rule-based analysis only. Run <code style={{ background: 'rgba(0,0,0,0.3)', padding: '1px 6px', borderRadius: 4 }}>python model/train_model.py</code> in the backend folder to train the model.</span>
        </div>
      )}
    </div>
  )
}

// ── How It Works ────────────────────────────────────────────

function HowItWorks() {
  const steps = [
    {
      num: '01', icon: '🔍',
      title: 'Input & OCR',
      text: 'Paste the internship description directly, or upload a poster image. Tesseract OCR extracts text from images automatically.'
    },
    {
      num: '02', icon: '🤖',
      title: 'ML Analysis',
      text: 'A Random Forest classifier trained on the Kaggle EMSCAD dataset (17,880 real-world job postings) provides baseline fraud probability.'
    },
    {
      num: '03', icon: '📋',
      title: '12-Rule Engine',
      text: 'A heuristic rule engine scans for fee demands, WhatsApp-only contacts, unrealistic salary claims, urgency language and more.'
    },
    {
      num: '04', icon: '⚖️',
      title: 'Weighted Scoring',
      text: 'ML score (40%), rule score (45%), and text quality (15%) are blended into a final confidence score with a FAKE / SUSPICIOUS / REAL verdict.'
    },
    {
      num: '05', icon: '📊',
      title: 'Explainable Results',
      text: 'Every flagged issue comes with a severity badge, explanation, and the exact excerpt from the text that triggered the rule.'
    },
    {
      num: '06', icon: '🛡️',
      title: 'Stay Protected',
      text: 'Understanding why a posting is flagged helps students recognize scam patterns and protect themselves in the future.'
    },
  ]
  return (
    <section className="how-section">
      <div className="container">
        <div className="section-label">Under the hood</div>
        <h2 className="section-title">How Detection Works</h2>
        <div className="steps-grid">
          {steps.map(s => (
            <div key={s.num} className="step-card">
              <div className="step-num">STEP {s.num}</div>
              <div className="step-icon">{s.icon}</div>
              <div className="step-title">{s.title}</div>
              <div className="step-text">{s.text}</div>
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}

// ── Dataset Info ────────────────────────────────────────────

function DatasetInfo() {
  return (
    <section className="dataset-section">
      <div className="container">
        <div className="section-label">Training Data</div>
        <h2 className="section-title" style={{ fontSize: 24, marginBottom: 24 }}>Dataset & Model</h2>
        <div className="dataset-card">
          <div className="dataset-icon">📦</div>
          <div className="dataset-info">
            <h3>Kaggle EMSCAD — Fake Job Postings Dataset</h3>
            <p>
              The ML model is trained on the Employment Scam Aegean Dataset (EMSCAD) containing 17,880 real-world
              job/internship postings — 866 fraudulent and 17,014 legitimate. Augmented with 400 India-specific
              synthetic samples covering WhatsApp scams, registration fee fraud, and unrealistic salary claims.
            </p>
            <div className="dataset-tags">
              <span className="dataset-tag">17,880 samples</span>
              <span className="dataset-tag">Random Forest</span>
              <span className="dataset-tag">TF-IDF (8k features)</span>
              <span className="dataset-tag">+India synthetic</span>
              <span className="dataset-tag">~90%+ accuracy</span>
            </div>
          </div>
          <a
            href="https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction"
            target="_blank"
            rel="noopener noreferrer"
            className="dataset-link"
          >
            View on Kaggle ↗
          </a>
        </div>
      </div>
    </section>
  )
}

// ── Main App ────────────────────────────────────────────────

export default function App() {
  const [tab, setTab] = useState('text')
  const [text, setText] = useState('')
  const [imageFile, setImageFile] = useState(null)
  const [imagePreview, setImagePreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [imageResult, setImageResult] = useState(null)
  const [error, setError] = useState(null)
  const [dragOver, setDragOver] = useState(false)

  const fileInputRef = useRef()
  const resultsRef = useRef()

  const handleFile = (file) => {
    if (!file) return
    setImageFile(file)
    const reader = new FileReader()
    reader.onload = e => setImagePreview(e.target.result)
    reader.readAsDataURL(file)
    setResult(null)
    setImageResult(null)
  }

  const loadSample = async (type) => {
    try {
      const res = await fetch('/api/sample')
      const data = await res.json()
      setText(data[type] || '')
      setTab('text')
      setResult(null)
    } catch {
      setError('Could not load sample — is the backend running?')
    }
  }

  const analyze = async () => {
    setError(null)
    setResult(null)
    setImageResult(null)
    setLoading(true)

    try {
      if (tab === 'text') {
        if (!text.trim()) { setError('Please enter some text to analyze.'); setLoading(false); return }
        const res = await fetch('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text })
        })
        const data = await res.json()
        if (data.error) throw new Error(data.error)
        setResult(data)
      } else {
        if (!imageFile) { setError('Please select an image to analyze.'); setLoading(false); return }
        const formData = new FormData()
        formData.append('image', imageFile)
        const res = await fetch('/api/analyze-image', { method: 'POST', body: formData })
        const data = await res.json()
        if (data.error) throw new Error(data.error)
        setImageResult(data)
        if (data.analysis) setResult(data.analysis)
      }

      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 100)
    } catch (e) {
      setError(e.message || 'Analysis failed. Make sure the backend server is running.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="container">
          <div className="header-inner">
            <div className="logo">
              <div className="logo-icon">🛡️</div>
              Intern<span className="logo-dot">Guard</span>
            </div>
            <div className="header-badge">AI · NLP · ML</div>
          </div>
        </div>
      </header>

      {/* Hero */}
      <section className="hero">
        <div className="container">
          <div className="hero-tag">Powered by ML + Rule Engine</div>
          <h1>Detect <span>Fake Internship</span><br />Posters Instantly</h1>
          <p>
            Upload a poster image or paste the internship text. Our multi-layer AI engine analyzes language patterns,
            design red flags, and cross-references 12 scam indicators to give you an instant verdict.
          </p>
        </div>
      </section>

      {/* Analysis Input */}
      <section className="analysis-section">
        <div className="container">
          <div className="analysis-card">
            <div className="tabs">
              <button className={`tab ${tab === 'text' ? 'active' : ''}`} onClick={() => setTab('text')}>
                📝 Paste Text
              </button>
              <button className={`tab ${tab === 'image' ? 'active' : ''}`} onClick={() => setTab('image')}>
                🖼️ Upload Image
              </button>
            </div>

            <div className="input-area">
              {tab === 'text' ? (
                <div className="textarea-wrapper">
                  <textarea
                    className="intern-textarea"
                    placeholder="Paste the internship posting text here…&#10;&#10;Example: 'URGENT HIRING! Earn ₹50,000/month from home! No experience needed!'"
                    value={text}
                    onChange={e => setText(e.target.value)}
                  />
                  <span className="char-count">{text.length} chars</span>
                </div>
              ) : (
                <>
                  {imagePreview ? (
                    <div className="image-preview-box">
                      <img src={imagePreview} alt="preview" />
                      <div className="preview-info">
                        <div className="preview-name">{imageFile?.name}</div>
                        <div className="preview-size">{(imageFile?.size / 1024).toFixed(1)} KB</div>
                      </div>
                      <button className="remove-btn" onClick={() => { setImageFile(null); setImagePreview(null); setResult(null); setImageResult(null); }}>
                        ✕ Remove
                      </button>
                    </div>
                  ) : (
                    <div
                      className={`drop-zone ${dragOver ? 'drag-over' : ''}`}
                      onDragOver={e => { e.preventDefault(); setDragOver(true) }}
                      onDragLeave={() => setDragOver(false)}
                      onDrop={e => { e.preventDefault(); setDragOver(false); handleFile(e.dataTransfer.files[0]) }}
                      onClick={() => fileInputRef.current?.click()}
                    >
                      <div className="drop-icon">📂</div>
                      <div className="drop-text">Drop your internship poster here</div>
                      <div className="drop-hint">PNG · JPG · WEBP · BMP — or click to browse</div>
                      <input ref={fileInputRef} type="file" accept="image/*" onChange={e => handleFile(e.target.files[0])} />
                    </div>
                  )}
                </>
              )}
            </div>

            <div className="input-toolbar">
              <div className="sample-btns">
                <button className="sample-btn fake" onClick={() => loadSample('fake')}>⚠ Load Fake Sample</button>
                <button className="sample-btn real" onClick={() => loadSample('real')}>✓ Load Real Sample</button>
              </div>
              <button className="analyze-btn" onClick={analyze} disabled={loading}>
                {loading ? <><span className="spinner" /> Analyzing…</> : <><span>🔍</span> Analyze Now</>}
              </button>
            </div>
          </div>

          {error && (
            <div style={{
              marginTop: 16,
              background: 'var(--red-glow)',
              border: '1px solid rgba(239,68,68,0.3)',
              borderRadius: 'var(--radius-md)',
              padding: '14px 18px',
              color: 'var(--red)',
              fontSize: 14,
              display: 'flex', gap: 10, alignItems: 'center'
            }}>
              ❌ {error}
            </div>
          )}
        </div>
      </section>

      {/* Results */}
      {(result || (imageResult && !result)) && (
        <div ref={resultsRef}>
          <div className="container">
            {result ? (
              <ResultsDashboard
                result={result}
                imageInfo={imageResult}
              />
            ) : (
              <div className="ocr-section">
                <div className="ocr-warning">
                  <span>⚠️</span>
                  <div>
                    <strong>OCR not available.</strong>
                    <div style={{ marginTop: 6, fontSize: 12 }}>{imageResult?.ocr_error}</div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      <HowItWorks />
      <DatasetInfo />

      <footer className="footer">
        <div className="container">
          <div className="footer-inner">
            <span>🛡️ <strong>InternGuard</strong> — Fake Internship Poster Detector</span>
            <span className="footer-mono">Built with Flask · React · scikit-learn</span>
          </div>
        </div>
      </footer>
    </div>
  )
}
