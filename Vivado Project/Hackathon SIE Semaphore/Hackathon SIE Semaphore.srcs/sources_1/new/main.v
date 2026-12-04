`timescale 1ns / 1ps
module main (
    input  wire       CLK100MHZ,
    input  wire       BTNU,         
    input  wire       BTND,         
    input  wire       BTNL,         
    input  wire       BTNC,         
    input  wire       BTNR,         
    output wire [3:0] VGA_R,
    output wire [3:0] VGA_G,
    output wire [3:0] VGA_B,
    output wire       VGA_HS,
    output wire       VGA_VS,
    output wire       UART_RXD_OUT  
);
    wire clk_40mhz;
    wire clk_locked;
    wire rst = ~clk_locked;
    wire video_on;
    wire [10:0] pixel_x;
    wire [9:0]  pixel_y;
    wire [1:0] auto_state;
    wire [3:0] tens_digit;
    wire [3:0] ones_digit;
    wire       sec_updated;
    reg        manual_mode  = 1'b0;
    reg  [1:0] manual_state = 2'd0;
    
    clk_wiz_0 clock_gen (
        .clk_in1  (CLK100MHZ),
        .clk_out1 (clk_40mhz),
        .locked   (clk_locked)
    );
    
    VGA_SYNC vga_ctrl (
        .clk      (clk_40mhz),
        .rst      (rst),
        .hsync    (VGA_HS),
        .vsync    (VGA_VS),
        .video_on (video_on),
        .pixel_x  (pixel_x),
        .pixel_y  (pixel_y)
    );
    
    semaphore_fsm sem_ctrl (
        .clk         (clk_40mhz),
        .rst         (rst),
        .state       (auto_state),
        .tens        (tens_digit),
        .ones        (ones_digit),
        .sec_updated (sec_updated)
    );
    
    reg       prev_manual_mode  = 1'b0;
    reg [1:0] prev_manual_state = 2'd0;
    reg       send_req          = 1'b0;
    reg [1:0] msg_type          = 2'd3;
    always @(posedge clk_40mhz or posedge rst) begin
        if (rst) begin
            manual_mode       <= 1'b0;
            manual_state      <= 2'd0;
            prev_manual_mode  <= 1'b0;
            prev_manual_state <= 2'd0;
            send_req          <= 1'b0;
            msg_type          <= 2'd3;
        end else begin
            if (BTNU)
                manual_mode <= 1'b0;
            else if (BTND)
                manual_mode <= 1'b1;
            if (BTNL)
                manual_state <= 2'd0;
            else if (BTNC)
                manual_state <= 2'd1;
            else if (BTNR)
                manual_state <= 2'd2;
            prev_manual_mode  <= manual_mode;
            prev_manual_state <= manual_state;
            send_req <= 1'b0;
            if (manual_mode) begin
                if (!prev_manual_mode || (manual_state != prev_manual_state)) begin
                    send_req <= 1'b1;
                    msg_type <= manual_state; 
                end
            end else begin
                if (prev_manual_mode || sec_updated) begin
                    send_req <= 1'b1;
                    msg_type <= 2'd3;         
                end
            end
        end
    end
    
    wire       tx_start;
    wire [7:0] tx_data;
    wire       tx_busy;
    uart_msg msg_sender (
        .clk      (clk_40mhz),
        .rst      (rst),
        .send_req (send_req),
        .msg_type (msg_type),
        .tens     (tens_digit),
        .ones     (ones_digit),
        .tx_busy  (tx_busy),
        .tx_start (tx_start),
        .tx_data  (tx_data)
    );
    uart_tx #(
        .CLK_FREQ (40_000_000),
        .BAUD     (115200)
    ) serial_tx (
        .clk      (clk_40mhz),
        .rst      (rst),
        .tx_start (tx_start),
        .tx_data  (tx_data),
        .tx       (UART_RXD_OUT),
        .tx_busy  (tx_busy)
    );
    
    wire tens_on, ones_on;
    seven_seg_vga draw_tens (
        .pixel_x  (pixel_x),
        .pixel_y  (pixel_y),
        .box_x    (11'd690),
        .box_y    (10'd20),
        .digit    (tens_digit),
        .pixel_on (tens_on)
    );
    seven_seg_vga draw_ones (
        .pixel_x  (pixel_x),
        .pixel_y  (pixel_y),
        .box_x    (11'd740),
        .box_y    (10'd20),
        .digit    (ones_digit),
        .pixel_on (ones_on)
    );
    wire show_counter = !manual_mode && (tens_on || ones_on);
    
    wire [1:0] active_state = manual_mode ? manual_state : auto_state;
    reg [11:0] rgb;
    always @(*) begin
        if (!video_on || show_counter)
            rgb = 12'h000;
        else case (active_state)
            2'd0:    rgb = 12'hF00; 
            2'd1:    rgb = 12'hFF0; 
            default: rgb = 12'h0F0; 
        endcase
    end
    assign VGA_R = rgb[11:8];
    assign VGA_G = rgb[7:4];
    assign VGA_B = rgb[3:0];
endmodule