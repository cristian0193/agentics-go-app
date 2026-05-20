package agent

import (
	"context"
	"fmt"

	"agentics-go-app/agent/llm"
)

// Agent orchestrates the agentic loop: send → tool calls → execute → repeat.
// It only knows the llm.Client interface — never the concrete provider SDK.
type Agent struct {
	client   llm.Client
	registry Registry
}

// New creates an agent with the given LLM client and the built-in tool registry.
func New(client llm.Client) *Agent {
	return &Agent{
		client:   client,
		registry: NewRegistry(),
	}
}

// Run executes the full agentic loop for a single user prompt.
// It keeps calling the LLM, executing requested tools, and feeding results back
// until the LLM signals it's done (stop_reason == "end_turn").
func (a *Agent) Run(ctx context.Context, userPrompt string) (string, error) {
	// 1. Initialize conversation with the user's message.
	messages := []llm.Message{
		{Role: llm.RoleUser, Content: userPrompt},
	}

	// 2. Build the tool list once — it doesn't change across iterations.
	tools := a.registry.ToLLMTools()

	// 3. The agentic loop.
	for {
		// 4. Call the LLM with the current conversation history.
		resp, err := a.client.Chat(ctx, llm.ChatRequest{
			Messages: messages,
			Tools:    tools,
		})
		if err != nil {
			return "", fmt.Errorf("llm chat error: %w", err)
		}

		// 5. Append the assistant's response to the conversation history.
		messages = append(messages, resp.Message)

		// 6. If the LLM is done, return its final text response.
		if resp.StopReason == "end_turn" {
			return resp.Message.Content, nil
		}

		// 7. The LLM wants to call tools. Execute each one and collect results.
		if resp.StopReason != "tool_use" {
			return "", fmt.Errorf("unexpected stop reason: %q", resp.StopReason)
		}

		for _, tc := range resp.Message.ToolCalls {
			result, err := a.registry.Execute(tc.Name, tc.Input)
			isError := err != nil
			if isError {
				result = err.Error()
			}

			// 8. Each tool result becomes a message in the conversation.
			//    The provider's client handles grouping if required (e.g. Anthropic
			//    bundles all tool results into a single user message).
			messages = append(messages, llm.Message{
				Role: llm.RoleTool,
				ToolResult: &llm.ToolResult{
					ToolCallID: tc.ID,
					Content:    result,
					IsError:    isError,
				},
			})
		}
		// Loop continues: send tool results back to the LLM.
	}
}
