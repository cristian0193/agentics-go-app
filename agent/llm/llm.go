package llm

import "context"

// Client is the interface any LLM provider must implement.
// The agent only talks to this interface — never to provider SDKs directly.
type Client interface {
	Chat(ctx context.Context, req ChatRequest) (ChatResponse, error)
}

// Tool defines a function the LLM can call.
type Tool struct {
	Name        string
	Description string
	InputSchema map[string]any // JSON Schema properties
}

// MessageRole identifies who sent a message.
type MessageRole string

const (
	RoleUser      MessageRole = "user"
	RoleAssistant MessageRole = "assistant"
	RoleTool      MessageRole = "tool"
)

// Message represents one turn in the conversation.
type Message struct {
	Role       MessageRole
	Content    string      // text (for user/assistant messages)
	ToolCalls  []ToolCall  // non-empty when the assistant requests tool calls
	ToolResult *ToolResult // non-nil when Role == RoleTool
}

// ToolCall is the LLM's request to execute a specific tool.
type ToolCall struct {
	ID    string
	Name  string
	Input []byte // raw JSON with the tool's parameters
}

// ToolResult is the outcome of executing a tool.
type ToolResult struct {
	ToolCallID string
	Content    string
	IsError    bool
}

// ChatRequest is what we send to the LLM.
type ChatRequest struct {
	Messages []Message
	Tools    []Tool
}

// ChatResponse is what we get back from the LLM.
type ChatResponse struct {
	Message    Message
	StopReason string // "end_turn" or "tool_use"
}
