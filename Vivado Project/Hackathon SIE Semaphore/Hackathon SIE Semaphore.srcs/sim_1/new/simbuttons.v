`timescale 1ns / 1ps
module simbuttons;

    reg        CLK100MHZ = 0;
    reg        BTNU = 0;
    reg        BTND = 0;
    reg        BTNL = 0;
    reg        BTNC = 0;
    reg        BTNR = 0;

    wire [3:0] VGA_R;
    wire [3:0] VGA_G;
    wire [3:0] VGA_B;
    wire       VGA_HS;
    wire       VGA_VS;

    main uut (
        .CLK100MHZ (CLK100MHZ),
        .BTNU      (BTNU),
        .BTND      (BTND),
        .BTNL      (BTNL),
        .BTNC      (BTNC),
        .BTNR      (BTNR),
        .VGA_R     (VGA_R),
        .VGA_G     (VGA_G),
        .VGA_B     (VGA_B),
        .VGA_HS    (VGA_HS),
        .VGA_VS    (VGA_VS)
    );

    // 100 MHz clock (10 ns period -> toggle every 5 ns)
    always #5 CLK100MHZ = ~CLK100MHZ;

    initial begin
        // Wait for clk_wiz_0 MMCM to lock (takes ~1-2 us in sim)
        #5000;

        // Switch to MANUAL mode (BTND)
        BTND = 1; #100; BTND = 0; #500;

        // Test Yellow (BTNC)
        BTNC = 1; #100; BTNC = 0; #500;

        // Test Green (BTNR)
        BTNR = 1; #100; BTNR = 0; #500;

        // Test Red (BTNL)
        BTNL = 1; #100; BTNL = 0; #500;

        // Switch back to AUTO mode (BTNU)
        BTNU = 1; #100; BTNU = 0; #2000;

        $stop;
    end

endmodule