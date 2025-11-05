import React, { useState, useEffect } from 'react';
import { 
  LineChart, Line, BarChart, Bar, PieChart, Pie, Cell,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  AreaChart, Area, RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis
} from 'recharts';
import './Dashboard.css';

// Color palette
const COLORS = ['#0088FE', '#00C49F', '#FFBB28', '#FF8042', '#8884D8'];

// Governance Copilot Component
function GovernanceCopilot() {
  const [messages, setMessages] = useState([
    { role: 'assistant', content: 'Hello! I\'m your AI Governance Copilot. Ask me anything about citizen services, forecasts, or resource allocation.' }
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);

  const handleSend = async () => {
    if (!input.trim()) return;

    const userMessage = { role: 'user', content: input };
    setMessages([...messages, userMessage]);
    setInput('');
    setLoading(true);

    try {
      const response = await fetch('/api/v1/copilot/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: input, history: messages })
      });
      
      const data = await response.json();
      setMessages([...messages, userMessage, { role: 'assistant', content: data.response }]);
    } catch (error) {
      setMessages([...messages, userMessage, { role: 'assistant', content: 'Error: Unable to process request.' }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="copilot-container">
      <div className="copilot-header">
        <h3>🤖 AI Governance Copilot</h3>
        <span className="status-badge">Online</span>
      </div>
      
      <div className="copilot-messages">
        {messages.map((msg, idx) => (
          <div key={idx} className={`message ${msg.role}`}>
            <div className="message-avatar">
              {msg.role === 'user' ? '👤' : '🤖'}
            </div>
            <div className="message-content">{msg.content}</div>
          </div>
        ))}
        {loading && <div className="message assistant"><div className="typing">Thinking...</div></div>}
      </div>
      
      <div className="copilot-input">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyPress={(e) => e.key === 'Enter' && handleSend()}
          placeholder="Ask me anything... (e.g., 'Show top 5 high-risk districts')"
        />
        <button onClick={handleSend} disabled={loading}>Send</button>
      </div>
      
      <div className="copilot-suggestions">
        <button onClick={() => setInput('Show top 5 high-risk districts next month')}>
          📊 High-risk districts
        </button>
        <button onClick={() => setInput('Generate resource allocation report')}>
          📄 Generate report
        </button>
        <button onClick={() => setInput('What are the forecasted complaints for healthcare?')}>
          🏥 Healthcare forecast
        </button>
      </div>
    </div>
  );
}

// District Heatmap Component
function DistrictHeatmap() {
  const [heatmapData, setHeatmapData] = useState([
    { district: 'Mumbai Central', complaints: 450, severity: 'high', lat: 19.0176, lng: 72.8561 },
    { district: 'Pune', complaints: 320, severity: 'medium', lat: 18.5204, lng: 73.8567 },
    { district: 'Nagpur', complaints: 280, severity: 'medium', lat: 21.1458, lng: 79.0882 },
    { district: 'Thane', complaints: 520, severity: 'critical', lat: 19.2183, lng: 72.9781 },
    { district: 'Nashik', complaints: 190, severity: 'low', lat: 19.9975, lng: 73.7898 }
  ]);

  return (
    <div className="card heatmap-card">
      <h3>📍 District-wise Complaint Heatmap</h3>
      
      <div className="heatmap-container">
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={heatmapData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="district" />
            <YAxis />
            <Tooltip />
            <Legend />
            <Bar dataKey="complaints" fill="#8884d8">
              {heatmapData.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={
                  entry.severity === 'critical' ? '#ff4444' :
                  entry.severity === 'high' ? '#ff9800' :
                  entry.severity === 'medium' ? '#ffd700' : '#4caf50'
                } />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      
      <div className="heatmap-legend">
        <span className="legend-item critical">🔴 Critical (500+)</span>
        <span className="legend-item high">🟠 High (400-500)</span>
        <span className="legend-item medium">🟡 Medium (200-400)</span>
        <span className="legend-item low">🟢 Low (<200)</span>
      </div>
    </div>
  );
}

// Forecast Trends Dashboard
function ForecastTrends() {
  const forecastData = [
    { day: 'Mon', health: 120, infrastructure: 80, safety: 60, sanitation: 90 },
    { day: 'Tue', health: 135, infrastructure: 85, safety: 65, sanitation: 95 },
    { day: 'Wed', health: 145, infrastructure: 90, safety: 70, sanitation: 100 },
    { day: 'Thu', health: 155, infrastructure: 95, safety: 75, sanitation: 105 },
    { day: 'Fri', health: 165, infrastructure: 100, safety: 80, sanitation: 110 },
    { day: 'Sat', health: 140, infrastructure: 75, safety: 70, sanitation: 85 },
    { day: 'Sun', health: 130, infrastructure: 70, safety: 65, sanitation: 80 }
  ];

  return (
    <div className="card forecast-card">
      <h3>📈 7-Day Forecast Trends by Category</h3>
      
      <ResponsiveContainer width="100%" height={300}>
        <AreaChart data={forecastData}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="day" />
          <YAxis />
          <Tooltip />
          <Legend />
          <Area type="monotone" dataKey="health" stackId="1" stroke="#ff6b6b" fill="#ff6b6b" />
          <Area type="monotone" dataKey="infrastructure" stackId="1" stroke="#4ecdc4" fill="#4ecdc4" />
          <Area type="monotone" dataKey="safety" stackId="1" stroke="#ffe66d" fill="#ffe66d" />
          <Area type="monotone" dataKey="sanitation" stackId="1" stroke="#95e1d3" fill="#95e1d3" />
        </AreaChart>
      </ResponsiveContainer>
      
      <div className="forecast-summary">
        <div className="summary-item">
          <span className="label">Peak Day:</span>
          <span className="value">Friday</span>
        </div>
        <div className="summary-item">
          <span className="label">Total Forecast:</span>
          <span className="value">3,450 requests</span>
        </div>
        <div className="summary-item">
          <span className="label">Trend:</span>
          <span className="value trend-up">↗ +12%</span>
        </div>
      </div>
    </div>
  );
}

// Optimization Summary
function OptimizationSummary() {
  const topAreas = [
    { area: 'Thane West', need: 'critical', resources: 5, gap: 8 },
    { area: 'Mumbai Central', need: 'high', resources: 7, gap: 5 },
    { area: 'Pune East', need: 'high', resources: 6, gap: 4 },
    { area: 'Nagpur South', need: 'medium', resources: 4, gap: 3 },
    { area: 'Nashik North', need: 'medium', resources: 3, gap: 2 }
  ];

  return (
    <div className="card optimization-card">
      <h3>⚙️ Top 5 Areas Needing Extra Resources</h3>
      
      <div className="optimization-list">
        {topAreas.map((area, idx) => (
          <div key={idx} className="optimization-item">
            <div className="item-header">
              <span className="rank">#{idx + 1}</span>
              <span className="area-name">{area.area}</span>
              <span className={`need-badge ${area.need}`}>{area.need}</span>
            </div>
            <div className="item-details">
              <div className="detail">
                <span className="label">Current Resources:</span>
                <span className="value">{area.resources}</span>
              </div>
              <div className="detail">
                <span className="label">Resource Gap:</span>
                <span className="value gap">{area.gap} units</span>
              </div>
            </div>
            <div className="progress-bar">
              <div className="progress" style={{width: `${(area.resources / (area.resources + area.gap)) * 100}%`}}></div>
            </div>
          </div>
        ))}
      </div>
      
      <button className="action-button">📊 Generate Allocation Plan</button>
    </div>
  );
}

// SHAP Explainability Overlay
function ExplainabilityOverlay({ requestId }) {
  const shapValues = [
    { feature: 'Request Urgency', contribution: 0.32, positive: true },
    { feature: 'Resource Availability', contribution: -0.21, positive: false },
    { feature: 'Historical Response Time', contribution: 0.19, positive: true },
    { feature: 'Citizen Feedback', contribution: 0.15, positive: true },
    { feature: 'Time Since Last Request', contribution: -0.08, positive: false }
  ];

  return (
    <div className="card explainability-card">
      <h3>🔍 Why This Decision? (SHAP Analysis)</h3>
      <p className="request-id">Request ID: {requestId || 'REQ-12345'}</p>
      
      <div className="shap-container">
        {shapValues.map((item, idx) => (
          <div key={idx} className="shap-item">
            <div className="feature-name">{item.feature}</div>
            <div className="contribution-bar">
              <div 
                className={`bar ${item.positive ? 'positive' : 'negative'}`}
                style={{width: `${Math.abs(item.contribution) * 200}px`}}
              >
                <span className="value">{item.contribution > 0 ? '+' : ''}{item.contribution.toFixed(2)}</span>
              </div>
            </div>
          </div>
        ))}
      </div>
      
      <div className="explanation-summary">
        <p><strong>Interpretation:</strong> This request was prioritized as <span className="priority-high">HIGH</span> because:</p>
        <ul>
          <li>✅ Urgency level is critical (+0.32)</li>
          <li>✅ Historical response time indicates importance (+0.19)</li>
          <li>⚠️ Limited resource availability (-0.21)</li>
        </ul>
      </div>
    </div>
  );
}

// Main Dashboard
function Dashboard() {
  const [activeTab, setActiveTab] = useState('overview');

  return (
    <div className="dashboard-container">
      <header className="dashboard-header">
        <div className="header-left">
          <h1>🏛️ AI Governance Platform</h1>
          <p>Maharashtra Government - Real-time Citizen Service Intelligence</p>
        </div>
        <div className="header-right">
          <div className="status-indicator">
            <span className="dot green"></span>
            <span>All Systems Operational</span>
          </div>
          <div className="user-info">
            <span>Officer Dashboard</span>
            <div className="avatar">👤</div>
          </div>
        </div>
      </header>

      <nav className="dashboard-nav">
        <button className={activeTab === 'overview' ? 'active' : ''} onClick={() => setActiveTab('overview')}>
          📊 Overview
        </button>
        <button className={activeTab === 'forecasts' ? 'active' : ''} onClick={() => setActiveTab('forecasts')}>
          📈 Forecasts
        </button>
        <button className={activeTab === 'optimization' ? 'active' : ''} onClick={() => setActiveTab('optimization')}>
          ⚙️ Optimization
        </button>
        <button className={activeTab === 'copilot' ? 'active' : ''} onClick={() => setActiveTab('copilot')}>
          🤖 AI Copilot
        </button>
      </nav>

      <main className="dashboard-content">
        {activeTab === 'overview' && (
          <div className="grid-layout">
            <DistrictHeatmap />
            <ForecastTrends />
            <OptimizationSummary />
            <ExplainabilityOverlay />
          </div>
        )}
        
        {activeTab === 'copilot' && (
          <div className="copilot-layout">
            <GovernanceCopilot />
          </div>
        )}
      </main>

      <footer className="dashboard-footer">
        <p>© 2024 AI Governance Platform | Author: Umang Vijay | 
          <a href="https://github.com/umangvijay/Ai-Governance-Platform" target="_blank" rel="noopener noreferrer">
            GitHub
          </a>
        </p>
      </footer>
    </div>
  );
}

export default Dashboard;
