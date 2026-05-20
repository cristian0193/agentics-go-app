package llm

import (
	"context"
	"fmt"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
)

// AnthropicClient implements Client using the Anthropic API.
type AnthropicClient struct {
	client anthropic.Client
	model  anthropic.Model
}

// NewAnthropicClient creates a client for the Anthropic API.
func NewAnthropicClient(apiKey string) *AnthropicClient {
	return &AnthropicClient{
		client: anthropic.NewClient(option.WithAPIKey(apiKey)),
		model:  anthropic.ModelClaudeSonnet4_6,
	}
}

// Chat sends messages to Claude and returns the response.
// It translates the common types to Anthropic-specific formats and back.
func (c *AnthropicClient) Chat(ctx context.Context, req ChatRequest) (ChatResponse, error) {
	messages := toAnthropicMessages(req.Messages)
	tools := toAnthropicTools(req.Tools)

	resp, err := c.client.Messages.New(ctx, anthropic.MessageNewParams{
		Model:     c.model,
		MaxTokens: 1024,
		Messages:  messages,
		Tools:     tools,
	})
	if err != nil {
		return ChatResponse{}, fmt.Errorf("anthropic api error: %w", err)
	}

	return fromAnthropicResponse(resp), nil
}

// toAnthropicMessages converts common Message slice to Anthropic's format.
// Key difference from OpenAI: Anthropic requires ALL tool results in a single
// user message, not one message per tool result.
func toAnthropicMessages(msgs []Message) []anthropic.MessageParam {
	var result []anthropic.MessageParam

	for i := 0; i < len(msgs); i++ {
		msg := msgs[i]

		switch msg.Role {
		case RoleUser:
			result = append(result, anthropic.NewUserMessage(
				anthropic.NewTextBlock(msg.Content),
			))

		case RoleAssistant:
			// The assistant message comes from response.ToParam() in the loop,
			// so we store it as-is via a separate mechanism. Here we handle
			// reconstructed assistant messages (e.g. for multi-turn replay).
			blocks := []anthropic.ContentBlockParamUnion{
				anthropic.NewTextBlock(msg.Content),
			}
			result = append(result, anthropic.MessageParam{
				Role:    anthropic.MessageParamRoleAssistant,
				Content: blocks,
			})

		case RoleTool:
			// Collect all consecutive tool result messages and bundle them into
			// a single user message — Anthropic's API requires this grouping.
			var toolBlocks []anthropic.ContentBlockParamUnion
			for i < len(msgs) && msgs[i].Role == RoleTool && msgs[i].ToolResult != nil {
				tr := msgs[i].ToolResult
				toolBlocks = append(toolBlocks,
					anthropic.NewToolResultBlock(tr.ToolCallID, tr.Content, tr.IsError),
				)
				i++
			}
			i-- // step back: the outer loop will increment
			result = append(result, anthropic.NewUserMessage(toolBlocks...))
		}
	}

	return result
}

// toAnthropicTools converts common Tool slice to Anthropic's ToolUnionParam format.
func toAnthropicTools(tools []Tool) []anthropic.ToolUnionParam {
	result := make([]anthropic.ToolUnionParam, len(tools))
	for idx, t := range tools {
		param := anthropic.ToolParam{
			Name:        t.Name,
			Description: anthropic.String(t.Description),
			InputSchema: anthropic.ToolInputSchemaParam{
				Properties: t.InputSchema,
			},
		}
		// Copy param before taking its address to avoid loop-variable aliasing.
		p := param
		result[idx] = anthropic.ToolUnionParam{OfTool: &p}
	}
	return result
}

// fromAnthropicResponse converts an Anthropic response to the common ChatResponse.
func fromAnthropicResponse(resp *anthropic.Message) ChatResponse {
	msg := Message{Role: RoleAssistant}
	var toolCalls []ToolCall

	for _, block := range resp.Content {
		switch b := block.AsAny().(type) {
		case anthropic.TextBlock:
			msg.Content = b.Text
		case anthropic.ToolUseBlock:
			toolCalls = append(toolCalls, ToolCall{
				ID:    b.ID,
				Name:  b.Name,
				Input: []byte(b.JSON.Input.Raw()),
			})
		}
	}

	msg.ToolCalls = toolCalls

	stopReason := "end_turn"
	if resp.StopReason == anthropic.StopReasonToolUse {
		stopReason = "tool_use"
	}

	return ChatResponse{Message: msg, StopReason: stopReason}
}
