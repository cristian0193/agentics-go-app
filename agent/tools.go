package agent

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"time"
	"unicode"

	"agentics-go-app/agent/llm"
)

// tool bundles the API-facing definition with the Go handler function.
// This is the key teaching type: one struct holds both sides of the contract.
type tool struct {
	Definition llm.Tool
	Handler    func(input []byte) (string, error)
}

// Registry maps tool names to their definitions and handlers.
type Registry map[string]tool

// NewRegistry creates a registry with the three built-in demo tools.
func NewRegistry() Registry {
	r := Registry{}

	r["get_current_time"] = tool{
		Definition: llm.Tool{
			Name:        "get_current_time",
			Description: "Returns the current system date and time.",
			InputSchema: map[string]any{}, // no parameters
		},
		Handler: handleGetCurrentTime,
	}

	r["calculator"] = tool{
		Definition: llm.Tool{
			Name:        "calculator",
			Description: "Evaluates a mathematical expression using +, -, *, /. Respects operator precedence.",
			InputSchema: map[string]any{
				"expression": map[string]any{
					"type":        "string",
					"description": "A math expression, e.g. '10 / 2 + 3 * 4'",
				},
			},
		},
		Handler: handleCalculator,
	}

	r["get_weather"] = tool{
		Definition: llm.Tool{
			Name:        "get_weather",
			Description: "Returns the current weather for a given location. (Demo: returns mock data.)",
			InputSchema: map[string]any{
				"location": map[string]any{
					"type":        "string",
					"description": "City name, e.g. 'Madrid' or 'New York'",
				},
			},
		},
		Handler: handleGetWeather,
	}

	return r
}

// ToLLMTools extracts the tool definitions for sending to the LLM.
func (r Registry) ToLLMTools() []llm.Tool {
	tools := make([]llm.Tool, 0, len(r))
	for _, t := range r {
		tools = append(tools, t.Definition)
	}
	return tools
}

// Execute dispatches a tool call by name and returns the result as a string.
func (r Registry) Execute(name string, input []byte) (string, error) {
	t, ok := r[name]
	if !ok {
		return "", fmt.Errorf("unknown tool: %q", name)
	}
	return t.Handler(input)
}

// ── Tool handlers ─────────────────────────────────────────────────────────────

func handleGetCurrentTime(_ []byte) (string, error) {
	return time.Now().Format("Monday, January 2, 2006 at 15:04:05 MST"), nil
}

type calcInput struct {
	Expression string `json:"expression"`
}

func handleCalculator(input []byte) (string, error) {
	var in calcInput
	if err := json.Unmarshal(input, &in); err != nil {
		return "", fmt.Errorf("invalid input: %w", err)
	}

	result, err := evalExpression(in.Expression)
	if err != nil {
		return "", err
	}

	// Format: omit decimal if it's a whole number
	if result == float64(int64(result)) {
		return strconv.FormatInt(int64(result), 10), nil
	}
	return strconv.FormatFloat(result, 'f', -1, 64), nil
}

type weatherInput struct {
	Location string `json:"location"`
}

func handleGetWeather(input []byte) (string, error) {
	var in weatherInput
	if err := json.Unmarshal(input, &in); err != nil {
		return "", fmt.Errorf("invalid input: %w", err)
	}

	// Mock data — replace with a real weather API call here.
	result := map[string]string{
		"location":    in.Location,
		"temperature": "22°C",
		"condition":   "Partly cloudy",
		"humidity":    "65%",
		"note":        "Mock data — connect a real weather API here (e.g. OpenWeatherMap)",
	}

	out, _ := json.MarshalIndent(result, "", "  ")
	return string(out), nil
}

// ── Calculator: recursive descent parser ──────────────────────────────────────
// Handles +, -, *, / with correct operator precedence (~60 lines, no deps).
// Grammar:
//   expr  → term  (('+' | '-') term)*
//   term  → factor (('*' | '/') factor)*
//   factor → number | '(' expr ')'

type parser struct {
	tokens []string
	pos    int
}

func evalExpression(expr string) (float64, error) {
	tokens := tokenize(expr)
	if len(tokens) == 0 {
		return 0, fmt.Errorf("empty expression")
	}
	p := &parser{tokens: tokens}
	result, err := p.parseExpr()
	if err != nil {
		return 0, err
	}
	if p.pos < len(p.tokens) {
		return 0, fmt.Errorf("unexpected token: %q", p.tokens[p.pos])
	}
	return result, nil
}

func (p *parser) parseExpr() (float64, error) {
	left, err := p.parseTerm()
	if err != nil {
		return 0, err
	}
	for p.pos < len(p.tokens) && (p.tokens[p.pos] == "+" || p.tokens[p.pos] == "-") {
		op := p.tokens[p.pos]
		p.pos++
		right, err := p.parseTerm()
		if err != nil {
			return 0, err
		}
		if op == "+" {
			left += right
		} else {
			left -= right
		}
	}
	return left, nil
}

func (p *parser) parseTerm() (float64, error) {
	left, err := p.parseFactor()
	if err != nil {
		return 0, err
	}
	for p.pos < len(p.tokens) && (p.tokens[p.pos] == "*" || p.tokens[p.pos] == "/") {
		op := p.tokens[p.pos]
		p.pos++
		right, err := p.parseFactor()
		if err != nil {
			return 0, err
		}
		if op == "*" {
			left *= right
		} else {
			if right == 0 {
				return 0, fmt.Errorf("division by zero")
			}
			left /= right
		}
	}
	return left, nil
}

func (p *parser) parseFactor() (float64, error) {
	if p.pos >= len(p.tokens) {
		return 0, fmt.Errorf("unexpected end of expression")
	}
	tok := p.tokens[p.pos]
	if tok == "(" {
		p.pos++
		val, err := p.parseExpr()
		if err != nil {
			return 0, err
		}
		if p.pos >= len(p.tokens) || p.tokens[p.pos] != ")" {
			return 0, fmt.Errorf("missing closing parenthesis")
		}
		p.pos++
		return val, nil
	}
	p.pos++
	return strconv.ParseFloat(tok, 64)
}

func tokenize(expr string) []string {
	var tokens []string
	var current strings.Builder
	for _, ch := range expr {
		if unicode.IsSpace(ch) {
			if current.Len() > 0 {
				tokens = append(tokens, current.String())
				current.Reset()
			}
		} else if ch == '+' || ch == '-' || ch == '*' || ch == '/' || ch == '(' || ch == ')' {
			if current.Len() > 0 {
				tokens = append(tokens, current.String())
				current.Reset()
			}
			tokens = append(tokens, string(ch))
		} else {
			current.WriteRune(ch)
		}
	}
	if current.Len() > 0 {
		tokens = append(tokens, current.String())
	}
	return tokens
}
