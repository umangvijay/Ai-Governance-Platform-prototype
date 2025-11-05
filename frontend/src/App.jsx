import React, { useState, useEffect } from 'react';
import './App.css';

// Dashboard Component
function Dashboard() {
  const [kpis, setKpis] = useState({
    avgResponseTime: 0,
    serviceCompletionRate: 0,
    citizenSatisfaction: 0,
    resourceUtilization: 0
  });
  
  const [requests, setRequests] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchDashboardData();
  }, []);

  const fetchDashboardData = async () => {
    try {
      // Fetch KPIs
      const response = await fetch('/api/v1/analytics/dashboard');
      const data = await response.json();
      
      setKpis({
        avgResponseTime: data.kpis.avg_response_time,
        serviceCompletionRate: data.kpis.service_completion_rate * 100,
        citizenSatisfaction: data.kpis.citizen_satisfaction,
        resourceUtilization: data.kpis.resource_utilization * 100
      });
      
      setLoading(false);
    } catch (error) {
      console.error('Error fetching dashboard data:', error);
      setLoading(false);
    }
  };

  if (loading) {
    return <div className="loading">Loading dashboard...</div>;
  }

  return (
    <div className="dashboard">
      <h1>AI Governance Platform - Maharashtra</h1>
      
      <div className="kpi-grid">
        <KPICard
          title="Avg Response Time"
          value={`${kpis.avgResponseTime.toFixed(1)} min`}
          target="30 min"
          status={kpis.avgResponseTime <= 30 ? 'good' : 'warning'}
        />
        <KPICard
          title="Service Completion"
          value={`${kpis.serviceCompletionRate.toFixed(1)}%`}
          target="95%"
          status={kpis.serviceCompletionRate >= 95 ? 'good' : 'warning'}
        />
        <KPICard
          title="Citizen Satisfaction"
          value={`${kpis.citizenSatisfaction.toFixed(1)}/5.0`}
          target="4.5/5.0"
          status={kpis.citizenSatisfaction >= 4.5 ? 'good' : 'warning'}
        />
        <KPICard
          title="Resource Utilization"
          value={`${kpis.resourceUtilization.toFixed(1)}%`}
          target="80%"
          status={kpis.resourceUtilization >= 70 && kpis.resourceUtilization <= 90 ? 'good' : 'warning'}
        />
      </div>

      <div className="content-grid">
        <RequestSubmissionForm />
        <RecentRequests />
        <ForecastChart />
        <ResourceMap />
      </div>
    </div>
  );
}

// KPI Card Component
function KPICard({ title, value, target, status }) {
  return (
    <div className={`kpi-card ${status}`}>
      <h3>{title}</h3>
      <div className="kpi-value">{value}</div>
      <div className="kpi-target">Target: {target}</div>
    </div>
  );
}

// Request Submission Form
function RequestSubmissionForm() {
  const [formData, setFormData] = useState({
    ward_id: '',
    service_type: 'health',
    description: '',
    urgency: 1
  });
  
  const [submitting, setSubmitting] = useState(false);
  const [message, setMessage] = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    setSubmitting(true);
    setMessage('');

    try {
      const response = await fetch('/api/v1/requests/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${localStorage.getItem('token')}`
        },
        body: JSON.stringify(formData)
      });

      const data = await response.json();
      
      if (response.ok) {
        setMessage(`Request submitted successfully! ID: ${data.request_id}`);
        setFormData({
          ward_id: '',
          service_type: 'health',
          description: '',
          urgency: 1
        });
      } else {
        setMessage(`Error: ${data.error}`);
      }
    } catch (error) {
      setMessage(`Error: ${error.message}`);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="card">
      <h2>Submit Service Request</h2>
      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label>Ward ID</label>
          <input
            type="text"
            value={formData.ward_id}
            onChange={(e) => setFormData({...formData, ward_id: e.target.value})}
            required
          />
        </div>

        <div className="form-group">
          <label>Service Type</label>
          <select
            value={formData.service_type}
            onChange={(e) => setFormData({...formData, service_type: e.target.value})}
          >
            <option value="health">Health</option>
            <option value="infrastructure">Infrastructure</option>
            <option value="safety">Safety</option>
            <option value="sanitation">Sanitation</option>
            <option value="education">Education</option>
          </select>
        </div>

        <div className="form-group">
          <label>Description</label>
          <textarea
            value={formData.description}
            onChange={(e) => setFormData({...formData, description: e.target.value})}
            rows="4"
            required
          />
        </div>

        <div className="form-group">
          <label>Urgency Level</label>
          <select
            value={formData.urgency}
            onChange={(e) => setFormData({...formData, urgency: parseInt(e.target.value)})}
          >
            <option value="0">Low</option>
            <option value="1">Medium</option>
            <option value="2">High</option>
          </select>
        </div>

        <button type="submit" disabled={submitting}>
          {submitting ? 'Submitting...' : 'Submit Request'}
        </button>

        {message && <div className={`message ${message.includes('Error') ? 'error' : 'success'}`}>{message}</div>}
      </form>
    </div>
  );
}

// Recent Requests Component
function RecentRequests() {
  const [requests, setRequests] = useState([
    { id: 'REQ-001', type: 'Health', priority: 'High', status: 'In Progress' },
    { id: 'REQ-002', type: 'Infrastructure', priority: 'Medium', status: 'Pending' },
    { id: 'REQ-003', type: 'Safety', priority: 'High', status: 'Completed' }
  ]);

  return (
    <div className="card">
      <h2>Recent Requests</h2>
      <div className="table-container">
        <table>
          <thead>
            <tr>
              <th>Request ID</th>
              <th>Type</th>
              <th>Priority</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {requests.map((req) => (
              <tr key={req.id}>
                <td>{req.id}</td>
                <td>{req.type}</td>
                <td><span className={`badge priority-${req.priority.toLowerCase()}`}>{req.priority}</span></td>
                <td><span className={`badge status-${req.status.toLowerCase().replace(' ', '-')}`}>{req.status}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// Forecast Chart Component
function ForecastChart() {
  return (
    <div className="card">
      <h2>Demand Forecast (Next 7 Days)</h2>
      <div className="chart-placeholder">
        <p>Chart visualization will be rendered here</p>
        <p>Showing predicted service demand by type</p>
      </div>
    </div>
  );
}

// Resource Map Component
function ResourceMap() {
  return (
    <div className="card">
      <h2>Resource Distribution</h2>
      <div className="map-placeholder">
        <p>Interactive map will be rendered here</p>
        <p>Showing resource locations and service requests</p>
      </div>
    </div>
  );
}

function App() {
  return (
    <div className="App">
      <Dashboard />
    </div>
  );
}

export default App;
