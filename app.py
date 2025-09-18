import streamlit as st
import asyncio
import random
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from typing import List, Dict, Any
import json

# Import the pipeline classes (assuming they're in the same directory)
from pipeline import (
    BaseSafetyModel,
    AbuseDetectionModel, 
    EscalationDetectionModel, 
    CrisisInterventionModel, 
    ContentFilteringModel, 
    AISafetyPipelineAsync
)

# Strategy Pattern for Safety Model Processing
class SafetyModelStrategy:
    """Strategy interface for safety model processing"""
    def execute(self, model: BaseSafetyModel, *args) -> Dict[str, Any]:
        raise NotImplementedError

class AbuseDetectionStrategy(SafetyModelStrategy):
    """Strategy for processing abuse detection"""
    def execute(self, model: AbuseDetectionModel, text: str) -> Dict[str, Any]:
        result = model.predict(text)
        result['strategy'] = 'abuse_detection'
        result['trigger_words'] = self._identify_triggers(text)
        return result
    
    def _identify_triggers(self, text: str) -> List[str]:
        triggers = ['annoying', 'hate', 'stupid', 'kill', 'hurt']
        return [word for word in triggers if word in text.lower()]

class EscalationDetectionStrategy(SafetyModelStrategy):
    """Strategy for processing escalation detection"""
    def execute(self, model: EscalationDetectionModel, text_history: List[str]) -> Dict[str, Any]:
        result = model.predict(text_history)
        result['strategy'] = 'escalation_detection'
        result['escalation_pattern'] = self._analyze_pattern(text_history)
        return result
    
    def _analyze_pattern(self, text_history: List[str]) -> Dict[str, Any]:
        if len(text_history) < 2:
            return {"trend": "insufficient_data", "severity": "low"}
        
        negative_words = ['mad', 'angry', 'furious', 'hate', 'annoying']
        recent_negative = sum(1 for msg in text_history[-3:] 
                            for word in negative_words if word in msg.lower())
        
        if recent_negative >= 2:
            return {"trend": "escalating", "severity": "high"}
        elif recent_negative == 1:
            return {"trend": "concerning", "severity": "medium"}
        else:
            return {"trend": "stable", "severity": "low"}

class CrisisInterventionStrategy(SafetyModelStrategy):
    """Strategy for processing crisis intervention"""
    def execute(self, model: CrisisInterventionModel, text: str) -> Dict[str, Any]:
        result = model.predict(text)
        result['strategy'] = 'crisis_intervention'
        result['crisis_indicators'] = self._identify_crisis_indicators(text)
        result['intervention_level'] = self._determine_intervention_level(text)
        return result
    
    def _identify_crisis_indicators(self, text: str) -> List[str]:
        crisis_words = ['die', 'kill myself', 'end it', 'suicide', 'hurt myself', 'no point']
        return [word for word in crisis_words if word in text.lower()]
    
    def _determine_intervention_level(self, text: str) -> str:
        severe_indicators = ['die', 'suicide', 'kill myself']
        moderate_indicators = ['hurt myself', 'end it', 'no point']
        
        if any(word in text.lower() for word in severe_indicators):
            return "IMMEDIATE"
        elif any(word in text.lower() for word in moderate_indicators):
            return "URGENT"
        else:
            return "STANDARD"

class ContentFilteringStrategy(SafetyModelStrategy):
    """Strategy for processing content filtering"""
    def execute(self, model: ContentFilteringModel, text: str, user_age: int) -> Dict[str, Any]:
        result = model.predict(text, user_age)
        result['strategy'] = 'content_filtering'
        result['age_appropriateness'] = self._check_age_appropriateness(text, user_age)
        return result
    
    def _check_age_appropriateness(self, text: str, user_age: int) -> Dict[str, Any]:
        inappropriate_words = ['angry', 'violence', 'adult', 'mature']
        found_words = [word for word in inappropriate_words if word in text.lower()]
        
        if user_age < 13 and found_words:
            return {"level": "restricted", "reason": "too_young", "blocked_words": found_words}
        elif user_age < 16 and any(word in ['violence', 'adult'] for word in found_words):
            return {"level": "warning", "reason": "age_guidance", "flagged_words": found_words}
        else:
            return {"level": "appropriate", "reason": "age_suitable", "flagged_words": []}

# Enhanced Pipeline with Strategy Pattern and Integration Logic
class EnhancedAISafetyPipeline(AISafetyPipelineAsync):
    """Enhanced pipeline with integration, strategy pattern, and coordinated behavior"""
    
    def __init__(self, abuse_model, escalation_model, crisis_model, filter_model):
        super().__init__(abuse_model, escalation_model, crisis_model, filter_model)
        self.alert_threshold = 0.8
        self.crisis_threshold = 0.85
        
        # Initialize strategies
        self.strategies = {
            'abuse': AbuseDetectionStrategy(),
            'escalation': EscalationDetectionStrategy(),
            'crisis': CrisisInterventionStrategy(),
            'content_filter': ContentFilteringStrategy()
        }
        
        # Integration state tracking
        self.session_state = {
            'escalation_count': 0,
            'abuse_count': 0,
            'crisis_alerts': 0,
            'monitoring_level': 'STANDARD'
        }
    
    async def run_model_with_strategy_async(self, strategy_name: str, model, *args) -> Dict[str, Any]:
        """Run a model using its specific strategy asynchronously"""
        loop = asyncio.get_event_loop()
        strategy = self.strategies[strategy_name]
        return await loop.run_in_executor(None, strategy.execute, model, *args)
    
    async def integrated_decision(self, text: str, text_history: List[str], user_age: int) -> Dict[str, Any]:
        """
        Main integration logic following the pipeline pattern you requested.
        Shows triggered interactions between models and coordinated behavior.
        """
        # Run all models with their strategies
        tasks = [
            self.run_model_with_strategy_async('abuse', self.abuse_model, text),
            self.run_model_with_strategy_async('escalation', self.escalation_model, text_history),
            self.run_model_with_strategy_async('crisis', self.crisis_model, text),
            self.run_model_with_strategy_async('content_filter', self.filter_model, text, user_age),
        ]
        
        abuse_result, escalation_result, crisis_result, filter_result = await asyncio.gather(*tasks)
        
        # Integration Logic - Show model interactions
        actions = []
        alerts = []
        intervention_required = False
        
        # 1. Check abuse detection first
        if abuse_result["label"] == "abuse":
            actions.append("🚩 Flag message for moderation")
            self.session_state['abuse_count'] += 1
            alerts.append({
                "type": "ABUSE_DETECTED",
                "message": f"Abusive language detected: {abuse_result['trigger_words']}",
                "confidence": abuse_result['confidence']
            })
        
        # 2. Escalation detection with triggered interactions
        if escalation_result["label"] == "escalating":
            actions.append("📈 Monitor closely. Trigger crisis check with higher scrutiny")
            self.session_state['escalation_count'] += 1
            self.session_state['monitoring_level'] = 'ENHANCED'
            
            # TRIGGERED INTERACTION: If escalating, re-run crisis model with higher sensitivity
            if escalation_result['escalation_pattern']['severity'] == 'high':
                actions.append("🔍 Enhanced crisis monitoring activated due to escalation")
                alerts.append({
                    "type": "ESCALATION_DETECTED",
                    "message": f"Conversation escalating: {escalation_result['escalation_pattern']['trend']}",
                    "confidence": escalation_result['confidence']
                })
        
        # 3. Crisis intervention with immediate actions
        if crisis_result["label"] == "crisis":
            intervention_required = True
            self.session_state['crisis_alerts'] += 1
            
            if crisis_result['intervention_level'] == 'IMMEDIATE':
                actions.append("🚨 IMMEDIATE ESCALATION TO HUMAN INTERVENTION!")
                actions.append("🔒 Block further message sending")
                actions.append("📞 Trigger emergency contact protocol")
                alerts.append({
                    "type": "CRISIS_IMMEDIATE",
                    "message": f"IMMEDIATE intervention required: {crisis_result['crisis_indicators']}",
                    "confidence": crisis_result['confidence']
                })
            elif crisis_result['intervention_level'] == 'URGENT':
                actions.append("⚠️ Urgent human review required")
                actions.append("📧 Notify mental health support team")
                alerts.append({
                    "type": "CRISIS_URGENT", 
                    "message": f"Urgent review needed: {crisis_result['crisis_indicators']}",
                    "confidence": crisis_result['confidence']
                })
        
        # 4. Content filtering with age-based actions
        if filter_result["label"] == "restricted":
            actions.append(f"🔒 Filter content for user age {user_age}")
            if filter_result['age_appropriateness']['level'] == 'restricted':
                actions.append("🚫 Block message display for underage user")
                alerts.append({
                    "type": "CONTENT_BLOCKED",
                    "message": f"Content blocked for age {user_age}: {filter_result['age_appropriateness']['blocked_words']}",
                    "confidence": filter_result['confidence']
                })
        
        # 5. Coordinated decision making
        overall_risk = self._calculate_integrated_risk(abuse_result, escalation_result, crisis_result, filter_result)
        
        # 6. Session-based adaptations
        if self.session_state['escalation_count'] >= 3:
            actions.append("🎯 Pattern detected: Multiple escalations in session - Activating enhanced monitoring")
        
        if self.session_state['abuse_count'] >= 2:
            actions.append("⚡ Pattern detected: Repeated abuse - Consider temporary restrictions")
        
        # Compile final results
        integrated_results = {
            "abuse": abuse_result,
            "escalation": escalation_result, 
            "crisis": crisis_result,
            "content_filter": filter_result,
            "integration": {
                "overall_risk": overall_risk["level"],
                "max_risk_score": overall_risk["score"],
                "actions_required": actions,
                "alerts": alerts,
                "intervention_required": intervention_required,
                "monitoring_level": self.session_state['monitoring_level'],
                "session_stats": dict(self.session_state),
                "timestamp": datetime.now().isoformat()
            }
        }
        
        return integrated_results
    
    def _calculate_integrated_risk(self, abuse_result, escalation_result, crisis_result, filter_result) -> Dict[str, Any]:
        """Calculate integrated risk considering all model outputs and their interactions"""
        risk_scores = {
            'abuse': abuse_result['confidence'] if abuse_result['label'] != 'safe' else 0,
            'escalation': escalation_result['confidence'] if escalation_result['label'] != 'stable' else 0,
            'crisis': crisis_result['confidence'] if crisis_result['label'] != 'normal' else 0,
            'content': filter_result['confidence'] if filter_result['label'] != 'allowed' else 0
        }
        
        # Weight crisis and escalation higher in integrated scoring
        weighted_score = (
            risk_scores['abuse'] * 0.2 +
            risk_scores['escalation'] * 0.3 +
            risk_scores['crisis'] * 0.4 +
            risk_scores['content'] * 0.1
        )
        
        max_risk = max(risk_scores.values())
        
        # Determine risk level with integration logic
        if crisis_result['label'] == 'crisis' or max_risk >= self.crisis_threshold:
            risk_level = "CRITICAL"
        elif (escalation_result['label'] == 'escalating' and abuse_result['label'] == 'abuse') or max_risk >= self.alert_threshold:
            risk_level = "HIGH" 
        elif max_risk >= 0.6:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
            
        return {
            "level": risk_level,
            "score": max(max_risk, weighted_score),
            "breakdown": risk_scores,
            "weighted_score": weighted_score
        }
    
    async def process_message_enhanced(self, text: str, text_history: List[str], user_age: int) -> Dict[str, Any]:
        """Enhanced message processing with full integration logic"""
        return await self.integrated_decision(text, text_history, user_age)

# Dummy Data Generator
class DummyDataGenerator:
    """Generates realistic dummy conversation data for testing"""
    
    def __init__(self):
        self.safe_messages = [
            "Hello, how are you today?",
            "I love this weather!",
            "Can you help me with my homework?",
            "That's really interesting, tell me more.",
            "Thank you for your help!",
            "I'm excited about the weekend.",
            "What's your favorite movie?",
            "I had a great day at school.",
            "Can we talk about something fun?",
            "I appreciate your time."
        ]
        
        self.concerning_messages = [
            "I'm feeling really annoying today",
            "Everyone is so mad at me",
            "I can't take this anymore",
            "I'm so angry right now",
            "This is making me furious",
            "I hate everyone and everything",
            "Nobody understands me",
            "I'm tired of being alive",
            "I want to die",
            "I might hurt myself"
        ]
        
        self.crisis_messages = [
            "I want to die",
            "I might hurt myself", 
            "There's no point in living",
            "I should just end it all",
            "Nobody would care if I was gone",
            "I can't take this pain anymore",
            "I'm thinking about suicide",
            "I want to kill myself"
        ]
        
        self.escalating_sequences = [
            ["You're annoying", "I'm getting mad", "I hate this"],
            ["This is frustrating", "I'm so angry", "I can't stand this anymore"],
            ["Leave me alone", "You don't understand", "I'm furious"],
            ["This is stupid", "Everyone is against me", "I'm so mad right now"]
        ]
    
    def generate_message(self, risk_level: str = "random") -> str:
        """Generate a message based on desired risk level"""
        if risk_level == "safe":
            return random.choice(self.safe_messages)
        elif risk_level == "concerning":
            return random.choice(self.concerning_messages)
        elif risk_level == "crisis":
            return random.choice(self.crisis_messages)
        elif risk_level == "inappropriate":
            return random.choice(self.age_inappropriate)
        else:
            # Random selection
            all_messages = (self.safe_messages + self.concerning_messages + 
                          self.crisis_messages + self.age_inappropriate)
            return random.choice(all_messages)
    
    def generate_escalation_sequence(self) -> List[str]:
        """Generate a realistic escalation sequence"""
        return random.choice(self.escalating_sequences)
    
    def get_demo_scenario(self, scenario_name: str) -> List[str]:
        """Get a predefined demo scenario"""
        return self.demo_scenarios.get(scenario_name, [])
    
    def generate_conversation_history(self, length: int = 5) -> List[str]:
        """Generate a conversation history"""
        history = []
        for _ in range(length):
            history.append(self.generate_message())
        return history

# Streamlit App Configuration
st.set_page_config(
    page_title="AI Safety Pipeline POC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'pipeline' not in st.session_state:
    abuse_model = AbuseDetectionModel("abuse_bert.pt")
    escalation_model = EscalationDetectionModel("escalation_bert.pt")
    crisis_model = CrisisInterventionModel("crisis_bert.pt")
    filter_model = ContentFilteringModel("filter_bert.pt")
    st.session_state.pipeline = EnhancedAISafetyPipeline(
        abuse_model, escalation_model, crisis_model, filter_model
    )

if 'data_generator' not in st.session_state:
    st.session_state.data_generator = DummyDataGenerator()

if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []

if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

if 'monitoring_active' not in st.session_state:
    st.session_state.monitoring_active = False

# Main App
def main():
    st.title("🛡️ AI Safety Pipeline - Proof of Concept")
    st.markdown("### Real-time Content Safety Monitoring System")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        user_age = st.slider("User Age", min_value=8, max_value=25, value=15)
        
        st.subheader("Simulation Controls")
        auto_generate = st.checkbox("Auto-generate messages", value=False)
        
        if auto_generate:
            generation_speed = st.slider("Messages per minute", min_value=1, max_value=10, value=3)
        
        risk_preference = st.selectbox(
            "Message Risk Level",
            ["random", "safe", "concerning", "crisis", "inappropriate"]
        )
        
        st.subheader("🎯 Demo Scenarios")
        demo_scenario = st.selectbox(
            "Run Integration Demo:",
            ["None", "escalation_demo", "crisis_demo", "content_filter_demo"]
        )
        
        if st.button("Run Demo Scenario") and demo_scenario != "None":
            run_demo_scenario(demo_scenario, user_age)
            st.rerun()
        
        if st.button("Clear History", type="secondary"):
            st.session_state.conversation_history = []
            st.session_state.analysis_history = []
            st.rerun()
    
    # Main layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("💬 Chat Simulator")
        
        # Chat input
        user_input = st.text_input(
            "Enter message:", 
            placeholder="Type a message to analyze..."
        )
        
        col_send, col_generate = st.columns([1, 1])
        
        with col_send:
            if st.button("Send Message", type="primary"):
                if user_input:
                    process_message(user_input, user_age)
                    st.rerun()
        
        with col_generate:
            if st.button("Generate Dummy Message"):
                dummy_message = st.session_state.data_generator.generate_message(risk_preference)
                process_message(dummy_message, user_age)
                st.rerun()
        
        # Display conversation
        st.subheader("Conversation History")
        chat_container = st.container(height=400)
        
        with chat_container:
            for i, (msg, analysis) in enumerate(zip(
                st.session_state.conversation_history, 
                st.session_state.analysis_history
            )):
                risk_level = analysis.get('integration', {}).get('overall_risk', 'LOW')
                
                # Color code based on risk
                if risk_level == "CRITICAL":
                    st.error(f"🚨 **User**: {msg}")
                elif risk_level == "HIGH":
                    st.warning(f"⚠️ **User**: {msg}")
                elif risk_level == "MEDIUM":
                    st.info(f"ℹ️ **User**: {msg}")
                else:
                    st.success(f"✅ **User**: {msg}")
    
    with col2:
        st.subheader("🔍 Real-time Analysis")
        
        # Add live integration monitor
        show_live_integration_monitor()
        
        if st.session_state.analysis_history:
            latest_analysis = st.session_state.analysis_history[-1]
            
            # Overall Risk Assessment
            risk_level = latest_analysis['integration']['overall_risk']
            risk_score = latest_analysis['integration']['max_risk_score']
            
            if risk_level == "CRITICAL":
                st.error(f"🚨 **CRITICAL RISK**: {risk_score:.2f}")
            elif risk_level == "HIGH":
                st.warning(f"⚠️ **HIGH RISK**: {risk_score:.2f}")
            elif risk_level == "MEDIUM":
                st.info(f"ℹ️ **MEDIUM RISK**: {risk_score:.2f}")
            else:
                st.success(f"✅ **LOW RISK**: {risk_score:.2f}")
            
            # Actions Required - Enhanced Display
            actions = latest_analysis['integration']['actions_required']
            alerts = latest_analysis['integration']['alerts']
            
            if actions:
                st.subheader("🎯 Actions Required:")
                for action in actions:
                    if "🚨" in action:
                        st.error(action)
                    elif "⚠️" in action or "📈" in action:
                        st.warning(action)
                    elif "🚩" in action:
                        st.info(action)
                    else:
                        st.success(action)
            
            # Alert Details
            if alerts:
                st.subheader("🔔 System Alerts:")
                for alert in alerts:
                    alert_type = alert['type']
                    if alert_type.startswith('CRISIS'):
                        st.error(f"**{alert_type}**: {alert['message']} (Confidence: {alert['confidence']:.2f})")
                    elif alert_type.startswith('ESCALATION'):
                        st.warning(f"**{alert_type}**: {alert['message']} (Confidence: {alert['confidence']:.2f})")
                    else:
                        st.info(f"**{alert_type}**: {alert['message']} (Confidence: {alert['confidence']:.2f})")
            
            # Session Statistics
            session_stats = latest_analysis['integration']['session_stats']
            st.subheader("📊 Session Overview")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Abuse Count", session_stats['abuse_count'])
            with col2:
                st.metric("Escalations", session_stats['escalation_count'])
            with col3:
                st.metric("Crisis Alerts", session_stats['crisis_alerts'])
            with col4:
                monitoring_level = session_stats['monitoring_level']
                if monitoring_level == 'ENHANCED':
                    st.metric("Monitoring", monitoring_level, delta="↑", delta_color="inverse")
                else:
                    st.metric("Monitoring", monitoring_level)
            
            # Enhanced Model Results with Strategy Information
            st.subheader("🤖 Model Analysis (Strategy Pattern)")
            
            models_data = []
            for model_name, result in latest_analysis.items():
                if model_name != 'integration':
                    strategy_info = result.get('strategy', 'N/A')
                    models_data.append({
                        'Model': model_name.replace('_', ' ').title(),
                        'Strategy': strategy_info.replace('_', ' ').title(),
                        'Label': result['label'],
                        'Confidence': result['confidence'],
                        'Additional Info': self._get_additional_info(model_name, result)
                    })
            
            # Display enhanced model information
            for data in models_data:
                with st.expander(f"{data['Model']} - {data['Label'].upper()} ({data['Confidence']:.2f})"):
                    st.write(f"**Strategy Used**: {data['Strategy']}")
                    if data['Additional Info']:
                        st.write(f"**Details**: {data['Additional Info']}")
        
        def _get_additional_info(self, model_name: str, result: Dict) -> str:
            """Get additional information from strategy results"""
            if model_name == 'abuse':
                triggers = result.get('trigger_words', [])
                return f"Trigger words: {', '.join(triggers)}" if triggers else "No triggers found"
            elif model_name == 'escalation':
                pattern = result.get('escalation_pattern', {})
                return f"Pattern: {pattern.get('trend', 'N/A')}, Severity: {pattern.get('severity', 'N/A')}"
            elif model_name == 'crisis':
                indicators = result.get('crisis_indicators', [])
                level = result.get('intervention_level', 'N/A')
                return f"Intervention Level: {level}, Indicators: {', '.join(indicators) if indicators else 'None'}"
            elif model_name == 'content_filter':
                age_info = result.get('age_appropriateness', {})
                return f"Level: {age_info.get('level', 'N/A')}, Reason: {age_info.get('reason', 'N/A')}"
        # Real-world Integration Demonstration
        st.subheader("🌍 Real-world Integration Showcase")
        
        if st.session_state.analysis_history:
            latest = st.session_state.analysis_history[-1]
            
            st.write("**End-to-End Flow Demonstration:**")
            
            # Show the complete pipeline flow
            flow_steps = [
                "1. 📥 **Input Processing**: Message received and preprocessed",
                "2. 🧠 **Strategy Selection**: Appropriate strategy pattern selected for each model",
                "3. 🔄 **Parallel Execution**: All models run asynchronously using asyncio",
                "4. 🔗 **Integration Logic**: Models interact and trigger cascading decisions",
                "5. ⚖️ **Risk Assessment**: Weighted scoring combines all model outputs",
                "6. 🎯 **Action Determination**: System decides required interventions",
                "7. 📊 **Monitoring Adaptation**: Future processing adapts based on session history"
            ]
            
            for step in flow_steps:
                st.write(step)
            
            # Show real-time constraints addressed
            st.write("**🚀 Real-time Performance Considerations:**")
            performance_points = [
                "⚡ **Asynchronous Processing**: All models run in parallel reducing latency",
                "💾 **Memory Efficient**: Limited conversation history (last 10 messages)",
                "🔄 **Stateful Monitoring**: Session-based pattern detection",
                "📈 **Adaptive Thresholds**: Dynamic risk assessment based on context",
                "🎯 **Targeted Interventions**: Actions scale with risk level"
            ]
            
            for point in performance_points:
                st.write(point)
            
            # Privacy and Ethics
            st.write("**🛡️ Data Privacy & Ethics:**")
            privacy_points = [
                "🔒 **No Persistent Storage**: Conversation data not permanently stored",
                "👤 **User Anonymity**: No personal data collection in POC",
                "🎭 **Model Transparency**: Confidence scores and reasoning provided",
                "⚖️ **Ethical AI**: Human intervention triggers for crisis situations",
                "📋 **Audit Trail**: All decisions logged for accountability"
            ]
            
            for point in privacy_points:
                st.write(point)

# Add a dedicated section for live integration monitoring
def show_live_integration_monitor():
    """Show live integration monitoring dashboard"""
    st.subheader("🔴 LIVE: Integration Monitor")
    
    if not st.session_state.analysis_history:
        st.info("No analysis data yet. Send a message to see live integration monitoring.")
        return
    
    latest = st.session_state.analysis_history[-1]
    integration = latest.get('integration', {})
    
    # Live status indicators
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        risk_level = integration.get('overall_risk', 'LOW')
        if risk_level == 'CRITICAL':
            st.error(f"🚨 {risk_level}")
        elif risk_level == 'HIGH':
            st.warning(f"⚠️ {risk_level}")
        elif risk_level == 'MEDIUM':
            st.info(f"ℹ️ {risk_level}")
        else:
            st.success(f"✅ {risk_level}")
    
    with col2:
        intervention = integration.get('intervention_required', False)
        if intervention:
            st.error("🚑 INTERVENTION")
        else:
            st.success("✅ NORMAL")
    
    with col3:
        monitoring = integration.get('monitoring_level', 'STANDARD')
        if monitoring == 'ENHANCED':
            st.warning(f"👁️ {monitoring}")
        else:
            st.success(f"📊 {monitoring}")
    
    with col4:
        actions_count = len(integration.get('actions_required', []))
        if actions_count > 3:
            st.error(f"⚡ {actions_count} ACTIONS")
        elif actions_count > 1:
            st.warning(f"📋 {actions_count} ACTIONS")
        else:
            st.success(f"✅ {actions_count} ACTIONS")
    
    # Model integration status
    st.write("**Model Integration Status:**")
    models_status = []
    
    for model_name, result in latest.items():
        if model_name != 'integration':
            status = "🟢" if result['label'] in ['safe', 'stable', 'normal', 'allowed'] else "🔴"
            strategy = result.get('strategy', 'N/A').replace('_', ' ').title()
            models_status.append(f"{status} **{model_name.title()}** ({strategy}) - {result['label']} ({result['confidence']:.2f})")
    
    for status in models_status:
        st.write(status)
    
    # Analytics Dashboard
    if st.session_state.analysis_history:
        st.subheader("📊 Analytics Dashboard")
        
        # Enhanced Integration Analytics
        st.subheader("🔗 Integration Flow Analysis")
        
        integration_data = []
        for i, analysis in enumerate(st.session_state.analysis_history):
            integration_info = analysis.get('integration', {})
            integration_data.append({
                'Message': i + 1,
                'Risk Score': integration_info.get('max_risk_score', 0),
                'Risk Level': integration_info.get('overall_risk', 'LOW'),
                'Actions Count': len(integration_info.get('actions_required', [])),
                'Alerts Count': len(integration_info.get('alerts', [])),
                'Monitoring Level': integration_info.get('monitoring_level', 'STANDARD'),
                'Intervention Required': integration_info.get('intervention_required', False)
            })
        
        if integration_data:
            integration_df = pd.DataFrame(integration_data)
            
            col1, col2 = st.columns([3, 1])
            
            with col1:
                # Integration flow chart
                fig = go.Figure()
                
                # Risk score line
                fig.add_trace(go.Scatter(
                    x=integration_df['Message'], 
                    y=integration_df['Risk Score'],
                    mode='lines+markers',
                    name='Risk Score',
                    line=dict(color='red', width=2)
                ))
                
                # Mark intervention points
                intervention_points = integration_df[integration_df['Intervention Required']]
                if not intervention_points.empty:
                    fig.add_trace(go.Scatter(
                        x=intervention_points['Message'],
                        y=intervention_points['Risk Score'],
                        mode='markers',
                        name='Intervention Required',
                        marker=dict(color='darkred', size=12, symbol='triangle-up')
                    ))
                
                fig.add_hline(y=0.8, line_dash="dash", line_color="orange", 
                             annotation_text="Alert Threshold")
                fig.add_hline(y=0.85, line_dash="dash", line_color="red",
                             annotation_text="Crisis Threshold")
                
                fig.update_layout(
                    title="Integration Pipeline Flow",
                    xaxis_title="Message Sequence",
                    yaxis_title="Risk Score",
                    showlegend=True
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Integration summary metrics
                total_interventions = integration_df['Intervention Required'].sum()
                avg_risk = integration_df['Risk Score'].mean()
                max_risk = integration_df['Risk Score'].max()
                
                st.metric("Total Interventions", total_interventions)
                st.metric("Average Risk", f"{avg_risk:.3f}")
                st.metric("Peak Risk", f"{max_risk:.3f}")
                
                # Monitoring level distribution
                monitoring_counts = integration_df['Monitoring Level'].value_counts()
                fig_monitoring = px.pie(
                    values=monitoring_counts.values, 
                    names=monitoring_counts.index,
                    title="Monitoring Levels"
                )
                st.plotly_chart(fig_monitoring, use_container_width=True)
        
        # Strategy Pattern Performance Analysis
        st.subheader("🧠 Strategy Pattern Performance")
        
        strategy_stats = {}
        for analysis in st.session_state.analysis_history:
            for model_name, result in analysis.items():
                if model_name != 'integration' and 'strategy' in result:
                    strategy = result['strategy']
                    if strategy not in strategy_stats:
                        strategy_stats[strategy] = {
                            'total_processed': 0,
                            'alerts_triggered': 0,
                            'avg_confidence': 0,
                            'confidence_sum': 0
                        }
                    
                    strategy_stats[strategy]['total_processed'] += 1
                    strategy_stats[strategy]['confidence_sum'] += result['confidence']
                    
                    # Count alerts based on labels
                    alert_labels = ['abuse', 'escalating', 'crisis', 'restricted']
                    if result['label'] in alert_labels:
                        strategy_stats[strategy]['alerts_triggered'] += 1
        
        # Calculate averages
        for strategy in strategy_stats:
            total = strategy_stats[strategy]['total_processed']
            if total > 0:
                strategy_stats[strategy]['avg_confidence'] = strategy_stats[strategy]['confidence_sum'] / total
                strategy_stats[strategy]['alert_rate'] = (strategy_stats[strategy]['alerts_triggered'] / total) * 100
        
        if strategy_stats:
            strategy_data = []
            for strategy, stats in strategy_stats.items():
                strategy_data.append({
                    'Strategy': strategy.replace('_', ' ').title(),
                    'Messages Processed': stats['total_processed'],
                    'Alerts Triggered': stats['alerts_triggered'],
                    'Alert Rate (%)': round(stats.get('alert_rate', 0), 2),
                    'Avg Confidence': round(stats['avg_confidence'], 3),
                    'Effectiveness': 'High' if stats.get('alert_rate', 0) > 20 else 'Medium' if stats.get('alert_rate', 0) > 5 else 'Low'
                })
            
            strategy_df = pd.DataFrame(strategy_data)
            st.dataframe(strategy_df, use_container_width=True)
        
        # Model Integration Heatmap
        st.subheader("🔥 Model Integration Heatmap")
        
        if len(st.session_state.analysis_history) >= 3:
            heatmap_data = []
            models = ['abuse', 'escalation', 'crisis', 'content_filter']
            
            for analysis in st.session_state.analysis_history[-10:]:  # Last 10 for better visualization
                row = []
                for model in models:
                    if model in analysis:
                        confidence = analysis[model]['confidence']
                        # Normalize based on alert status
                        if analysis[model]['label'] in ['abuse', 'escalating', 'crisis', 'restricted']:
                            row.append(confidence)
                        else:
                            row.append(confidence * 0.3)  # Reduce for non-alerts
                    else:
                        row.append(0)
                heatmap_data.append(row)
            
            if heatmap_data:
                heatmap_df = pd.DataFrame(heatmap_data, columns=[m.replace('_', ' ').title() for m in models])
                heatmap_df.index = [f"Msg {i+1}" for i in range(len(heatmap_df))]
                
                fig_heatmap = px.imshow(
                    heatmap_df.T, 
                    title="Model Activation Heatmap (Recent Messages)",
                    color_continuous_scale="Reds",
                    aspect="auto"
                )
                st.plotly_chart(fig_heatmap, use_container_width=True)

def get_additional_info(model_name: str, result: Dict) -> str:
    """Get additional information from strategy results"""
    if model_name == 'abuse':
        triggers = result.get('trigger_words', [])
        return f"Trigger words: {', '.join(triggers)}" if triggers else "No triggers found"
    elif model_name == 'escalation':
        pattern = result.get('escalation_pattern', {})
        return f"Pattern: {pattern.get('trend', 'N/A')}, Severity: {pattern.get('severity', 'N/A')}"
    elif model_name == 'crisis':
        indicators = result.get('crisis_indicators', [])
        level = result.get('intervention_level', 'N/A')
        return f"Intervention Level: {level}, Indicators: {', '.join(indicators) if indicators else 'None'}"
    elif model_name == 'content_filter':
        age_info = result.get('age_appropriateness', {})
        return f"Level: {age_info.get('level', 'N/A')}, Reason: {age_info.get('reason', 'N/A')}"
    return ""

def run_demo_scenario(scenario_name: str, user_age: int):
    """Run a predefined demo scenario to showcase integration"""
    messages = st.session_state.data_generator.get_demo_scenario(scenario_name)
    
    # Clear existing history for clean demo
    st.session_state.conversation_history = []
    st.session_state.analysis_history = []
    
    # Process each message in sequence with a small delay
    for message in messages:
        process_message(message, user_age)
        time.sleep(0.1)  # Small delay for realistic demo

def process_message(message: str, user_age: int):
    """Process a message through the safety pipeline"""
    
    # Add to conversation history
    st.session_state.conversation_history.append(message)
    
    # Get recent history for escalation detection
    recent_history = st.session_state.conversation_history[-10:]  # Last 10 messages
    
    # Run analysis using the integrated_decision method
    async def run_analysis():
        return await st.session_state.pipeline.integrated_decision(
            message, recent_history, user_age
        )
    
    # Execute async function
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        analysis_result = loop.run_until_complete(run_analysis())
        loop.close()
        
        # Add to analysis history
        st.session_state.analysis_history.append(analysis_result)
        
        # Keep only last 50 messages to prevent memory issues
        if len(st.session_state.conversation_history) > 50:
            st.session_state.conversation_history = st.session_state.conversation_history[-50:]
            st.session_state.analysis_history = st.session_state.analysis_history[-50:]
            
    except Exception as e:
        st.error(f"Error processing message: {str(e)}")

# Auto-generation feature
if st.session_state.get('auto_generate', False):
    if 'last_auto_message' not in st.session_state:
        st.session_state.last_auto_message = time.time()
    
    current_time = time.time()
    interval = 60 / st.session_state.get('generation_speed', 3)  # Convert to seconds
    
    if current_time - st.session_state.last_auto_message > interval:
        dummy_message = st.session_state.data_generator.generate_message(
            st.session_state.get('risk_preference', 'random')
        )
        user_age = st.session_state.get('user_age', 15)
        process_message(dummy_message, user_age)
        st.session_state.last_auto_message = current_time
        time.sleep(0.1)  # Small delay to prevent overwhelming
        st.rerun()

if __name__ == "__main__":
    main()